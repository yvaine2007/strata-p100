# Qwen4-35B-A3B (`QUASAR-QAT Q6_K`, `Q8_0`, `UD-Q4/Q6_K_XL`) & Qwen3.8-Flash-Next (`NVFP4-GPTQ`) — Tesla P100 (`sm_60`) Updates (Dec 8–16, 2026)

New Pascal `sm_60` CUDA and Haswell AVX2 CPU kernels, runtime optimizations, and tuned configurations built on **[Niko1221/Strata](https://github.com/Niko1221/Strata) (`v0.2.25`)** between **December 8 and December 16, 2026**, without modifying the earlier `qwen4 35b a3b patches/` bundle.

> **Credits:** Core Strata engine, `q4_lite` / `flash_next` geometries, KV streaming, DFlash2/MTP runtimes, and `NVFP4` support are by **[Niko1221/Strata](https://github.com/Niko1221/Strata)**. Weights tested here: QUASAR-QAT `Qwen4-35B-A3B Q6_K` + Dec 7 Unsloth MTP (`rt-iq4nl`), and `Maximilian228` `Qwen3.8-Flash-Next NVFP4-GPTQ` + `DFlash2` (`q4_0-selq4.pack`).

---

## What's New Since `qwen4 35b a3b patches/` (Dec 7)

### 1. Qwen3.8-Flash-Next (`NVFP4-GPTQ`, `STRATA_GEOMETRY=flash_next`)
- **Pascal `sm_60` `NVFP4` (`type == 40`) XMAD GPU expert kernels** (`src/kq_expert_sm60.cuh`):
  - `eval_nvfp4_row` + `gu_kernel_xmad<40>` (fused gate+up+SwiGLU+`q8_1` with `tail_off` `s_gate`/`s_up` scales) and `down_b32_kernel_xmad<40>` (shared-memory `kUe4m3` LUT + XMAD + `s_down` scale), plus `down_b32_kernel_xmad<7>` (`Q5_1` down).
- **Coalesced `__half2` `NVFP4` FP16 prefill dequant** (`src/iq_kernels.cu`):
  - `dequant_nvfp4_flat_f16_kernel` and `dequant_nvfp4_gu_f16_kernel` (`uint4` / `__half2` stores).
- **L1D-prepacked 2-row AVX2 `NVFP4` CPU expert kernels** (`src/nvfp4_avx2.cpp`):
  - Pre-packs `Q8_0` activations (`a.qs`, `a.dy`) into `[b * NT + t]` L1D-friendly layout + `row2_dot<NT>` (2 weight rows at once for `NT <= 3`, software prefetching).
- **Generalized `sm_60` `HFMA2` FlashDecoding `int8` decode attention for `G=12`** (`src/qsa_attn_sm60.cuh`, `src/qsa_decode_attn.cu`):
  - Template-parameterized `kG` (`G=8` for Qwen4, **`G=12` for Qwen3.8-Flash-Next**) with `reduce12_16` half-warp reduce-scatter and 12-head `spt_dup` accumulation.
- **Generalized `sm_60` `HFMA2` `[qs | d]` Hyper-Connections for `LR=320, Q8_KC=640`** (`src/fused_gr.cu`):
  - Extends `STRATA_GR_Q8_SM60=12/13` (`gr_down_q8p_hfma2_sm60_kernel` and `gr_up_q8p_hfma2_sm60_kernel`) from Qwen4 (`LR=256, Q8_KC=1024`) to Qwen3.8-Flash-Next (`LR=320, Q8_KC=640`).

### 2. Qwen4-35B-A3B (`QUASAR-QAT Q6_K`, `Q8_0`, `UD-Q4/Q6_K_XL`, `STRATA_GEOMETRY=q4_lite`)
- **Mapping-B `LDG.128` XMAD `Q6_K` GPU expert kernels** (`src/kq_expert_sm60.cuh`):
  - Dedicated `gu_q6k_kernel_sm60` and `down_q6k_512_kernel_sm60` (16B `LDG.128` + funnel-shift into per-warp smem buffers + XMAD).
- **Coalesced `__half2` `Q6_K` GPU dequant** (`src/iq_kernels.cu`):
  - 1 warp = 1 `block_q6_K` (`dequant_q6_k`, `dequant_q6k_flat_f16_kernel`, `dequant_q6k_gu_f16_kernel`) with `uint4` / `__half2` stores.
- **Pascal `sm_60` `HFMA2` In-Place `Q8_0` Dense & LM-Head GEMV** (`src/q8_sm60.cuh`):
  - `kernel_hfma2` (`STRATA_Q8_SM60_HFMA2`, auto-enabled on `sm_60`) using `PRMT+HSUB2` `int8 -> half2` conversion (`q8_u32_to_h2`, `x_u32_to_h2_div128`) and `__hfma2`, plus `tile_b <= 32768` single-tile threshold.
- **Activation-packed multi-token AVX2 `Q6_K`, `Q4_K`, `Q5_1` CPU expert kernels** (`src/kq_dots_avx2.{hpp,cpp}`, `src/kq_avx2.cpp`, `src/iq_avx2.cpp`):
  - Bit-exact 2-row pre-packed `NT=1..8` kernels (`q6_k_gu_rows_avx2`, `q6_k_rows_avx2` ~56 GB/s, `q5_1_rows_avx2`, `q4_k_gu_rows_avx2`, `q4_k_rows_avx2`, enabled for `nt >= 1`), plus 4-way unrolled `q8k_quant_avx2` with `_mm256_sad_epu8` `bsums`.
- **MTP `HC_Q8` slab, penalty-aware argmax drafting, faster coupled sampling, & head zeroing** (`src/sampler.cu`, `src/verify_kernels.cu`, `engine/src/core/{mtp,native_dense}.cpp`, `src/native_dense_zero_heads_test.cpp`):
  - `STRATA_MTP_HC_Q8` (packs the 6 MTP HC projections into a `Q8_0` `[qs|d]` slab).
  - `STRATA_MTP_PENALTY=1` / `STRATA_MTP_PENALTY_TEMP` + `coupled_split_part_kernel` (device `top_k` from `*dp`, ~3× faster per draft step) + `STRATA_SPEC_PROB_MIN_P`.
  - `STRATA_ZERO_ATTN_HEADS` (e.g. `39:9,12` on Qwen4 `Q6_K` QUASAR-QAT) + contiguous `NativeDense` shard/HC slabs.
  - Multi-GPU `--layer-split` + `--draft dflash2` deferred-draft fix (`engine/src/program/generate.cpp`): routes `df2_deferred` `df2.context()` and `df2.draft()` calls through `df2_win_taps(dfr_n, err)` instead of stage 0's `ver.tap_dev()`, preventing `dflash2: the taps buffer moved after capture` / illegal memory access crashes when `STRATA_DF2_LOOKUP_SKIP>0` fires on 2+ GPUs.
  - **Ported `@Darkstarrd-dev` PR #6/#7 `sm_60` & VRAM/streaming wins (A/B verified on `qwen4-q6-k`):**
    - `STRATA_ROPE_TABLE_SKIP=1` (`src/rope_table_skip.hpp`, `layer.cpp`, `native_rope.cu`): omits `cos_tab`/`sin_tab` when native RoPE + indexer run on-device, reclaiming `64.0 MiB` VRAM (`4,655 → 4,681` resident `Q6_K` expert cache slots).
    - `STRATA_KV_STREAM_FAST=1` (`src/host_ranges.hpp`, `src/kv_stream.cu`): zero-spill 128-bit vectorized KV streaming without integer division or serial PCIe waits.
    - `F2I.U8.F16.TRUNC` `sm_60` fix (`src/fused_gr.cu`, `s2_expert_grouped.cu` via `f16_bits.hpp`).
    - MTP single-stream opts (`mtp.hpp`, `mtp.cpp`): `STRATA_MTP_PRIORITY=1`, `native_mmvq_pair`, `mtp_greedy_select_prob` (guarded when `STRATA_MTP_PENALTY` is off; `STRATA_MTP_FUSE_HEAD_GR=0` kept in `qwen4-35b-q6_k.json`).
    - `sm_60` decode/prefill micro-opts: `STRATA_RESIDENT_PLAN_FAST=1`, `combine_k_vec4`, 2048-wide `bf16` aux CTA, and fused prefill (`STRATA_PF_FUSE_COMBINE_WRITE=1`, `STRATA_PF_FUSE_INJECT=1`, `STRATA_PF_SG_DOT=1`, `STRATA_GDN_CONVL2=1`).
  - `dequant_wide_on()` enabled on `sm_60` (`dequant_bf16.cu`), `gdn_ab_body` `n == 2048` unroll (`verify_kernels.cu`), and `native_swiglu_quantize_q8_1` (`shared_expert.cu`).

---

## Headline Results (1× Tesla P100-PCIE-16GB + Xeon E5-2697 v3, 256K Context)

| Setup | Floor | Median | Avg | Max | Long Prompt | Details |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Qwen4 `QUASAR-QAT Q6_K` + Dec 7 MTP (`qwen4-q6-k`, greedy)** | `89.3` | `130.7` | **`121.6 tok/s`** | `139.6` | `1,081–1,179 tok/s` | `4,655` VRAM slots (`45.5%`), `STRATA_ZERO_ATTN_HEADS=39:9,12` |
| **Qwen4 `QUASAR-QAT Q6_K` + Dec 7 MTP (`qwen4-q6-k`, sampled `rp=1.05`)** | `88.6` | `119.7` | **`116.4 tok/s`** | `134.3` | `1,075–1,177 tok/s` | `STRATA_MTP_PENALTY=1`, `STRATA_SPEC_PROB=1` |
| **Qwen3.8-Flash-Next `NVFP4-GPTQ` + `DFlash2` (`qwen3.8-fn-nvfp4`)** | `45.8` | `58.9` | **`55.6 tok/s`** (`49.4–50.0` in Dec 16 A/B) | `66.6` | `450–534 tok/s` | `3,388–3,390` VRAM slots, `91.21%` top-1 / `0.0718 KL` vs `UD-Q5_K_XL` |

---

## Applying the Patches & Building

### Recommended — Build Directly From Vendored Engine

The complete pre-patched source tree (including all live Dec 8–16 P100 `sm_60` updates) is vendored under [`../engine/qwen4/`](../engine/qwen4/):

```bash
cmake -S engine/qwen4/engine -B build-q4lite-sm60 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=60 \
  -DSTRATA_EXPERIMENTAL_SM60=ON
cmake --build build-q4lite-sm60 -j $(nproc)
```

*(Serve via `engine/qwen4/terminal/serve/server.py` with `PYTHONPATH=engine/qwen4/terminal`.)*

### Legacy Patch Flow

Choose one of the three `-p1` patches under `patches/`:

- **Option A — Fresh `Niko1221/Strata` `v0.2.25` (`781d7d5`):**
  ```bash
  git clone --depth 1 --branch v0.2.25 https://github.com/Niko1221/Strata.git Strata-qwen4
  cd Strata-qwen4
  git apply "/path/to/P100-Strata-Special-Kernels/qwen4-q6k-and-qwen38-nvfp4/patches/01-strata-0.2.25-qwen4-qwen38-dec16-full.patch"
  ```
- **Option B — On top of upstream Qwen4 PRs (`b21b75e`):**
  ```bash
  git apply "/path/to/P100-Strata-Special-Kernels/qwen4-q6k-and-qwen38-nvfp4/patches/02-p100-sm60-qwen4-qwen38-dec16-kernels.patch"
  ```
- **Option C — Incremental upgrade on top of `qwen4 35b a3b patches/` (Dec 7 `strata-0.2.25-qwen4-p100-full.patch`):**
  ```bash
  git apply "/path/to/P100-Strata-Special-Kernels/qwen4-q6k-and-qwen38-nvfp4/patches/03-dec08-dec16-incremental-over-dec07.patch"
  ```

Then build for **Qwen4 (`q4_lite`)** and/or **Qwen3.8-Flash-Next (`flash_next`)** using the commands in `build-flags.txt` (CUDA 12.x, `-DCMAKE_CUDA_ARCHITECTURES=60`).

---

## Contents

- `patches/`: `01-strata-0.2.25-qwen4-qwen38-dec16-full.patch`, `02-p100-sm60-qwen4-qwen38-dec16-kernels.patch`, `03-dec08-dec16-incremental-over-dec07.patch`
- `src/`: standalone copies of `kq_expert_sm60.cuh`, `nvfp4_avx2.cpp`, `qsa_attn_sm60.cuh`, `qsa_decode_attn.cu`, `q8_sm60.cuh`, `kq_dots_avx2.{hpp,cpp}`, `kq_avx2.cpp`, `iq_avx2.cpp`, `fused_gr.cu`, `iq_kernels.cu`, `kv_stream.cu`, `rope_table_skip.hpp`, `host_ranges.hpp`, `sampler.cu`, `verify_kernels.cu`, `native_dense_zero_heads_test.cpp`
- `run/`: `qwen4-35b-q6_k.json`, `qwen38-nvfp4-gptq.json`
- `llama-swap/qwen4-qwen38-entry.yaml`: drop-in `llama-swap` entries for `qwen3.8-fn-nvfp4` and `qwen4-q6-k`
- `bin/strata-drop-cache`: updated page-cache dropper
- `REPORT.md`, `BASE-COMMIT.txt`, `CHANGED-FILES.txt`, `build-flags.txt`
