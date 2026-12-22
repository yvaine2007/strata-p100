# Qwen4-35B-A3B NariQ on Tesla P100 (`sm_60`) — Optimization & Benchmark Report (v12)

**Hardware:** 1× Tesla P100-PCIE-16GB (`sm_60`, CUDA 12.9) + Xeon E5-2697 v3 (14C/28T Haswell AVX2+FMA) + 125 GiB DDR4 RAM.  
**Model:** `nari-labs/Qwen4-35B-A3B-NariQ-GGUF` (`qwen4-35b-a3b-nariq-2p50-vram-p1-no-ple.gguf`, exact NariQ trellis experts) + locally extracted `IQ4_NL` dense trunk + ISTA-DASLab BF16 n-gram engram (PLE, RAM) + Dec-7 MTP (`IQ4_NL` runtime pack) + `mmproj-F16` CPU vision. 256K context (`--kv int8`, 12288 tokens resident).

---

## 1. Speed progression

| Stage | Decode (greedy) | Long prefill | Notes |
| --- | --- | --- | --- |
| **v10** (previous bundle state) | 126.1–179.7 tok/s (148.9 avg, 147.5 med) | 937–951 tok/s | 4-stream prefill, `--prefill 2048`, permanent prefill workspace |
| **v11 diagnostic** (HFMA2 prefill GEMMs, pattn=2, in-place IQ4_NL) | 81.6 tok/s (acceptance bug, see §3) | 1144 tok/s @10K (diagnostics on) | Prefill kernels landed; MTP acceptance collapsed 72.5% → 47.9% |
| **v12 final (this bundle)** | **130.4–179.7 tok/s (154.5 avg, 160.1 med)**; sampled 125.2–187.6 (156.0 avg) | **1229–1234 tok/s** (10K & 18K) | All of §2; acceptance restored |

Full v12 suite (`tools/bench_h2h.py`, results `nariq-v12-final`):

| Case | Prompt (tok/s) | Decode | MTP accept |
| --- | --- | --- | --- |
| greedy: code (LRU cache) | 298 (57 tok) | 179.7 tok/s | 340/453 (75.1%) |
| greedy: code (lock-free ring buffer) | 296 | 160.1 tok/s | 302/439 (68.8%) |
| greedy: prose (trade fairs) | 302 | 130.4 tok/s | 194/296 (65.5%) |
| greedy: thinking (N-Queens) | 297 | 163.1 tok/s | 418/565 (74.0%) |
| greedy: ~10K prompt | 1229 | 149.2 tok/s | 223/292 (76.4%) |
| greedy: ~18K prompt | 1234 | 144.3 tok/s | 231/328 (70.4%) |
| sampled rp1.05 (6 cases) | same prompts | 125.2–187.6 tok/s (156.0 avg) | 62.2–86.9% |

Quality checks: math `347×89 = 30,883` ✓ (and `2^15−1`); 2×2-quadrant vision image answered correctly (all four colors). One stock-code correctness pass over generated code per case. Note: vision answers were occasionally terse in v9/v10 runs of this harness (`(0, 0, 255)` only) — pre-existing variance, not a v12 change.

## 2. What v12 changed

### Decode correctness/speed
- **Deferred IQ4_NL head packing (bug fix).** `NativeHead::load()` previously repacked `output.weight` in-place at load; `MtpDrafter::bind()` then gathered draft-vocab rows through MTP's raw-GGUF row layout from the *packed* buffer, corrupting the draft head (acceptance 72.5% → 47.9%, 81.6 tok/s). Packing is now `NativeHead::pack_iq4nl_inplace()`, called from `generate.cpp` immediately after the existing Q8_0 in-place head-pack blocks — i.e. after `mtp.bind`/`df2.bind`/slot drafters have gathered. `to_host()` also refuses IQ4_NL-in-place heads. Verified live: pack line prints after `mtp: draft head over 40525 tokens`; acceptance back to ~75%.
- **`STRATA_PATTN_SM60=2` → `1`.** The HFMA2 score/value variant measured 1075 ms vs 1012 ms (`=1`) on 10K prefill (stage_rows/FP32 softmax dominate); `=2` also cost a conversion pass. `=1` is faster and bit-exact.
- **`STRATA_MTP_FUSE_HEAD_GR=1`** adopted from sweep: +~2 tok/s avg on the 3-case sweep (153.8→156.7), thinking-case acceptance 387/559 → 408/561. `--spec 7` and `--spec-min-p 0.65` measured tied with baseline; kept `--spec 6 / 0.70`.

### Prefill: NariQMoE `run_prefill`
- **Warp-shared FP16 LUT dequant** (`k_dequant_q3_nl_gu_f16`, `k_dequant_q3_nl_d_f16`): one `__shared__ uint16_t s_lut[8][8]` per warp (8 converts/warp instead of per-lane `__floats2half2_rn` ×2048) — bench 7.76 ms → 3.57 ms for 256 experts (2.17×), bit-identical output. Down-projection kernel rebuilt Grid 2048×64 → **512×256** (4 rows/block, 2 warps/row).
- **8 streams** (`kPfStreams` 4→8) with dynamic fitting: `(8,512) → (8,256) → (4,256) → (2,256)` chunk/stream configurations by available workspace bytes. **One shared cuBLAS handle** for all streams (measured ~8 MiB VRAM *per handle* — 8 handles = 64 MiB does not fit beside a loaded model; this was a live OOM caught in v12 verification and fixed), stream set per dispatch, zero cuBLAS workspace (`kPfCublasWsBytes=0`, HGEMM on sm_60 needs none), all-or-nothing stream/handle creation.
- **Zero permanent prefill workspace:** `load()` no longer allocates the pf arena; `run_prefill` borrows the caller-supplied region tail (see below) and only lazily allocates when offered none. `run_verify_combine`'s partials moved into `VerifyWs::parts_tmp` (512 KiB) so the verify path never touches the prefill arena.
- Stack arrays (`cnt/off/cur/order[256]`) replace per-layer heap vectors in the dispatch loop.

10K prefill stage time (diagnostics on, `STRATA_PREFILL_TIMING=1`): 8961 ms (v11) → 7649 ms — router+shared 3914 → 2917 ms, hc_down 633 → 376 ms, gdn 1343 → 1063 ms, qsa_proj 570 → 464 ms. Micro-test (`tools/test_nariq_moe.cu`): Prefill(T=128, HGEMM) vs Verify(T=7) cos = **0.99993**, max_abs_diff 0.0030; MoE-only T=4096 prefill 3384 tok/s; verify unchanged at 1.3 ms (T=1) / 5.8 ms (T=7) per 40 layers.

### VRAM reclaim → `--prefill 4096`
- **Region-tail workspace:** `Prefill::Impl` gains `nariq_pf_ws/bytes` = the shared attention/MoE region tail past the MoE-half buffers (dead by MoE time), passed to `run_prefill` — the 93 MiB (8×512) workspace costs +0 MiB.
- **Aliased HC scratch:** `g_hc_scratch[dev][1][*]` aliases `[0][*]` in `native_dense.cpp` (prompt cls=0 and single-token decode cls=1 never run concurrently; aliases are *not* pushed to `weights_`, so `release()` frees each buffer once) — **−64 MiB**.
- **Halved GEMM scratch/workspace for NariQ** (`gemm_scratch_elems()`/`gemm_ws_bytes()` used identically in `init`/`relayout`/`bytes_needed_impl`): largest dense GEMM weight is exactly 16M elements (`attn_qkv` 2048×8192) → 32M→16M FP16 scratch, cuBLAS ws 32→8 MiB. With `STRATA_DEQUANT_SIDE=1` that is 64 MiB total = **+0 net**, and the side dequant measurably helps prefill.
- `STRATA_EMB_REUSE_ACCOUNT=1` (bo aliases emb; stop double-counting) and NariQ headroom gate 512→180 MiB in `generate.cpp` so `own_fits(4096)` passes honestly. Result: `chunk 4096 tokens` taken with **146 MiB free after all 8 verify graphs**.

### Rejected by measurement
- `--prefill 5120`: boots, chunk taken, but 14 MiB free after graphs → first request OOMs (`mtp: step capture: out of memory`). Kept 4096 (the plan's ≥180 MiB-free precondition was not met).
- `--spec 7`, `--spec-min-p 0.65`: tied with baseline on the 3-case sweep.

## 3. Engine architecture (as vendored)

- **Load-time transcode:** `NariQMoE::load` decodes all 40×256 trellis experts once from `qwen4-35b-a3b-nariq-2p50-vram-p1-no-ple.gguf` into 16B-aligned `Q3_NL_256` (PRMT 4-wide 8-entry LUT + XMAD `mad.wide.s16`), 11.48 GiB VRAM-resident. No FWHT/trellis ALU at runtime, no PCIe expert traffic.
- **Decode/verify:** graph-capturable windows (`run_verify`, T=1..8) with smem dedup (kMaxGrpC=2, 0 stack spill, 64 regs) — 40-layer MoE ≈1.3 ms @T=1, ≈5.8 ms @T=7; live window ≈19 ms at avg T≈4 (verify) + ≈2 ms draft.
- **Prefill:** per-layer router → shared expert (dense GEMMs) + routed experts grouped by token count (descending), each expert: warp-LUT dequant GU+D → gather → `cublasHgemm` GU → SwiGLU → `cublasHgemm` D → weighted accumulate, round-robin over 8 streams.
- **Dense/head:** IQ4_NL in-place LDG.128 packing for the `Q8_0`-shaped dense GEMVs and the output head; BF16 prefill GEMMs via Pascal HFMA2 `cublasHgemm` (`STRATA_HGEMM_SM60=3`, `STRATA_HGEMM_CHECK=1` → 0 non-finite over the full diagnostic run).

## 4. Remaining gap to targets

The session targets were ~200 tok/s decode and ~2000 tok/s prefill. v12 lands at 130–180 decode (peak 187.6 sampled) and ~1230 long prefill. Per the original plan's re-plan criteria (peak <195 or prefill <1650), further work would be architectural — candidates identified during profiling, **not** in this bundle: 4-bit HC projections (`STRATA_HC_Q4`, est. −1.5 ms/window decode), direct `Q8_0→FP16` HC prefill, and Split-K MoE GEMMs for small per-expert token counts (router+shared is still 38% of 10K prefill).

## 5. Provenance

v1–v11 (NariQ bring-up, HFMA2 prefill, pattn, in-place IQ4_NL) were built in earlier sessions on `Niko1221/Strata` branch `qwen4-p100`; v12 (this bundle's delta over v10) implemented the deferred head-pack fix, warp-LUT dequant, 8-stream/region-reuse prefill, the VRAM reclaim enabling chunk 4096, and the config sweeps above. Base commit `c84775f`; see [`BASE-COMMIT.txt`](BASE-COMMIT.txt) and [`CHANGED-FILES.txt`](CHANGED-FILES.txt).
