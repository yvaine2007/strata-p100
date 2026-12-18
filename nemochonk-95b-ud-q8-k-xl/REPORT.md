# NemoChonk Nano 95B (`UD-Q8_K_XL`) on Tesla P100 (`sm_60`) — Optimization & Benchmark Report

**Hardware:** 1× Tesla P100-PCIE-16GB (`sm_60`, CUDA 12.9) + Xeon E5-2697 v3 (14C/28T Haswell AVX2+FMA) + 125 GiB DDR4 RAM.  
**Model:** `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` (`UD-Q8_K_XL`, 2 shards) + `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` + `mmproj-F16.gguf` (Pixtral CPU vision).

---

## 1. Speed Progression: Baseline vs Final

| Stage | Decode (`tg`) | Long Prefill (`pp`) | Context | Key Change |
| --- | --- | --- | --- | --- |
| **Starting Baseline** | ~27 tok/s | ~180 tok/s | 131K | Initial P100 bring-up before `sm_60` / AVX2 / cold-staging optimizations |
| **Final (`UD-Q8_K_XL`, 18K pp / 128 tg)** | **43.27 tok/s** | **581.77 tok/s** | **256K Elastic** | All P100 `sm_60` + pinned 3-slot cold staging + AVX2 2-row Q8 MXFP4 + `Q8_0` MTP (`2.55 tok/step`) |
| **Final (`UD-Q8_K_XL`, 32K pp / 16K tg)** | **49.15 tok/s** | **570.67 tok/s** | **256K Elastic** | Sustained 16K output with **87.4% MTP acceptance** (`2.75 tok/step`) + 117 Elastic VMM borrows (234 MiB) |

### Full 256K Elastic VMM Measurements (`--ctx 262144 --elastic 1 --kv-init 4096 --chunk 4096 --mtp 1 --mtp-depth 2 --promote 0`)

| Prompt (`pp`) | Output (`tg`) | Prefill (`tok/s`) | Decode (`tok/s`) | MTP Accept | VRAM Hit% | Elastic VMM Borrows |
| ---: | ---: | ---: | ---: | --- | ---: | --- |
| 512 | 128 | 348.07 | 45.31 | 75.5% (2.51 tok/step) | 40.9% | — |
| 18,432 | 128 | 581.77 | 43.27 | 77.5% (2.55 tok/step) | 40.8% | — |
| 32,768 | 16,386 | 570.67 | 49.15 | 87.4% (2.75 tok/step) | 41.9% | 117 chunks (234 MiB) |

> **Why `UD-Q8_K_XL` over `MXFP4_MOE`?**  
> Both keep the 95B routed experts in Mistral's native **MXFP4** (`46.22 GiB`). `UD-Q8_K_XL` preserves the dense trunk (attention, GDP, embeddings, dense FFN) at near-original FP16/BF16/F32 precision (`8.56 GiB` in VRAM) instead of quantizing the trunk to `Q8_0` (`5.23 GiB`). In the 32K/16K test, `UD-Q8_K_XL` reached **87.4%** MTP acceptance (`49.15 tok/s` decode) while staying well above 500 tok/s prefill (`570.67–581.77 tok/s`).

### Live HTTP (`temperature=1.0, top_p=1.0, min_p=0.005`) Coding Prompt Measurements
In OpenCode / sampled serving (`temperature > 0`), `strata-nemochonk` previously fell back to single-token decode (~30–35 tok/s, zero MTP). With the full OpenCode decode optimization stack:
- **Lossless Sampled MTP (`NcEngine::step_mtp_sampled`)** + **GPU `min_p` candidate compaction (`nc_filter_logits_minp_f32`)**
- **Dead MTP catch-up MoE+FFN skip** (`nullptr` in the all-accepted branch)
- **Templated `R=2` FP16 GEMV (`k_f16_gemv_vec_t`)** + **specialized grouped MXFP4 (`cnt=1..4,8` with block-level `sc_half` factoring)**
- **Disjoint GPU scratch aliasing** + **zero-copy pinned `PromoWorker` with `STRATA_NC_PROMO_MAX_PER_STEP=4`** + **`STRATA_NC_OUTPUT_Q8=1`** (`output.weight` quantized to `Q8_0` in VRAM, freeing ~700 MiB for `75/512` MoE slots/layer)
- **Tuned runtime (`--chunk 2048 --promote 3`)** (keeps 18K prefill at **534.31 tok/s** while maximizing VRAM expert hits):

Measured on the Python LRU cache + unit tests coding prompt (`temperature=1.0, top_p=1.0, min_p=0.005`):
- **Host-side sampled MTP (initial):** `33.3 tok/s` (`287/448` = 64.1% accept)
- **GPU `min_p` sampled MTP (`--chunk 4096 --promote 0`):** `37.7 tok/s` (`289/444` = 65.1% accept)
- **+ `R=2` GEMV, scratch aliasing, grouped MXFP4, `PromoWorker` cap, `STRATA_NC_OUTPUT_Q8=1` (`--chunk 2048 --promote 3`, `gen=512`):** `42.20 tok/s`
- **Sustained coding output (`--chunk 2048 --promote 3`, `STRATA_NC_OUTPUT_Q8=1`, `gen=1835`):** **`50.76 tok/s`** (`1089/1492` = **73.0% MTP accept**, `2.46 tok/step`)!

---

## 2. Optimizations Implemented

1. **Pascal `sm_60` `dp4a` Fallback (`engine/include/strata/kernels/dp4a.hpp`)**
   - Emulates `__dp4a` on GP100 (`sm_60`) via `PRMT` sign-extension + four `XMAD.S16` instructions so INT8 dot products run cleanly on P100.
2. **Native FP16 Trunk Storage + `cublasHgemm` on `sm_60` (`nc_engine.cu`, `nc_kquant_kernels.cu`)**
   - `STRATA_NC_BF16_AS_F16=1` stores BF16 trunk weights natively as FP16 on GP100, eliminating per-step BF16→FP16 conversion overhead.
   - `nc_kquant_linear_f32` uses `cublasHgemm` + `k_widen_f16_inplace_sm60` for `F16` weights on `sm_60`.
   - `STRATA_NC_HGEMM_SM60=1` + `STRATA_NC_MOE_HGEMM_MIN=8` routes dense & batched MoE prefill GEMMs through `cublasHgemm`.
3. **DSA 4-Way Stacking (`fused_in_mode=41`, `nc_engine.cu`)**
   - Stacks Q/K/V/idx projections into a single batched projection to cut kernel launch and memory traffic during prefill.
4. **3-Slot Pinned Zero-Copy Cold Expert Staging (`nc_engine.cu`)**
   - Fixed `use_cold_stage` guard (`m.host_arena != nullptr` instead of `!m.pinned_mxfp4_no_host` so it stays active when `--promote 0`).
   - `STRATA_NC_PIN_HOST_ARENA=1` pins `host_arena` via `cudaHostRegisterReadOnly` (and cleans up via `unpin_host_arena()` on `unload()`).
   - 3-slot `d_cold_stage` with GPU-side `cudaStreamWaitEvent` pipelining overlaps H2D cold-expert copies with compute.
5. **Calibrated Dynamic GPU/CPU Cold-Expert Split (`nc_engine.cu`)**
   - Tuned cost model (`STRATA_NC_COLD_DMA_US=320`, `STRATA_NC_COLD_CPU_BASE_US=40`, `STRATA_NC_COLD_CPU_TOK_US=8`) balances PCIe Gen3 H2D staging vs 26-thread AVX2 CPU execution.
   - Skips unused `d_moe_*_q8` VRAM allocation when `kquant_expert_count == 0`, freeing VRAM for extra MoE slots (`55/512 slots/MoE` initially at 256K elastic).
6. **AVX2 2-Row Branch-Free MXFP4 CPU Kernels (`nc_cpu_mxfp4.{hpp,cpp}`, `nc_cpu_mxfp4_avx2.cpp`)**
   - Parallel `tls_out_` reduction (Phase 3) and parallel `kq_x_q8_` activation quantization (Phase 4).
   - 2-row multi-token branch-free AVX2+FMA MXFP4×Q8 kernel for cold experts during prefill and decode.
7. **GGUF `Q8_0` MTP Support & Dead-Compute Skip (`nc_engine.cu`)**
   - Loads `blk.40.*` GGUF MTP tensors from `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`.
   - Skips dead MTP DSA+MoE compute when `out_h == nullptr` (KV-only prefix append).
   - Fixed `gguf_load_moe_experts_placed` `eprof` slot indexing (`exp_order[s]`).
8. **256K Elastic CUDA VMM Context (`--elastic 1 --kv-init 4096 --ctx 262144`)**
   - Reserves 256K virtual address space at load and maps only 4K KV tokens initially (~45 MiB).
   - Because 32 of NemoChonk's 40 layers are $O(1)$ GDP linear-attention layers, the entire 256K KV + indexer cache across all 8 trunk + 1 MTP DSA MQA layers is only **2.81 GiB**.
   - As sessions grow, 2 MiB VRAM chunks are borrowed from the MoE expert pool while evicted experts fall back seamlessly to the `46.22 GiB` host RAM pool — leaving ~2.19 GiB (~24 slots/MoE) headroom even at 262,144 tokens.
9. **Strata Web Chat, Vision, and `llama-swap` Integration (`nc_http_server.hpp`, `server.py`, `nemochonk_dialect.py`)**
   - Built-in chat UI at `/`, `/v1/status` live telemetry, SSE keepalives during vision encode and long prefill.
   - `server.py` `Vision.reader_args` updated so `vision.model` is optional (enabling `strata-vision-pixtral` with `mmproj-F16.gguf` alone), plus `fit_max_tokens: true` for long OpenCode sessions.
