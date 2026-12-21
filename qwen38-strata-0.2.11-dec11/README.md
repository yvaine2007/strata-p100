# Qwen3.8-Flash-Next Updates on Strata 0.2.11 (Dec 8–11, 2026)

Incremental Tesla P100 (`sm_60`) updates for **Qwen3.8-Flash-Next** on **Strata 0.2.11** (created Dec 8–11, 2026), kept separate from `smart-iq3s/` and `looped-qwen38-iq3s/` so the earlier patches remain untouched.

## What's Added

1. **In-Place Plane-Packed `Q6_K` (`STRATA_Q6_INPLACE=1`, +0.0 MiB VRAM)** (`src/kq_dense_sm60.cuh`, `native_mmvq.{hpp,cu}`, `dequant_bf16.cu`, `native_dense.cpp`, `native_head.cpp`):
   - Packs `Q6_K` weights in-place into `[ql: nb*128 | qh: nb*64 | sc: nb*16 | d: nb*2]`.
   - `kernel_q6p_xmad` (`T == 1`, `LDG.128`, up to `539 GB/s` on GP100 = `1.48×` over raw `Q6_K`), `kernel_q6p_hfma2` (`T >= 2`, `LDG.128` + `__hfma2`), and `dequant_q6_k_packed_kernel`.
2. **Pascal `sm_60` `HFMA2` `[qs | d]` Hyper-Connections for `LR=320, Q8_KC=640`** (`src/fused_gr.cu`):
   - `gr_down_q8p_hfma2_sm60_kernel` and `gr_up_q8p_hfma2_sm60_kernel` (`STRATA_GR_Q8_SM60=12/13/14`) ported and generalized for Qwen3.8-Flash-Next (`LR=320, Q8_KC=640`).
3. **Probabilistic DFlash2 Drafting + Viterbi Lookahead + Sampling Penalties** (`src/dflash2.cu`, `dflash2.{hpp,cpp}`, `generate.cpp`):
   - `STRATA_DF2_SPEC_PROB=1` (Philox 4x32-10 lossless probabilistic draft sampling), backward discounted Viterbi DP over the `rows × 16` candidate trellis, and repetition/frequency/presence penalty support in `select_kernel`.
4. **Next-Layer Dense L2 Prefetch & CPU Share Token Cap** (`verify.cpp`, `verify_kernels.{hpp,cu}`, `prefill.cpp`):
   - `STRATA_L2_PF=1` / `STRATA_L2_PF_MIB` (`l2_prefetch_kernel`) prefetches next-layer dense weights into L2 while waiting for CPU experts; `STRATA_PREFILL_CPU_SHARE_NT` configures the CPU share threshold.

## Applying

- **Recommended — Build directly from the vendored engine** ([`../engine/qwen38-0.2.11/`](../engine/qwen38-0.2.11/)):
  ```bash
  cmake -S engine/qwen38-0.2.11 -B build-sm60 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=60 -DSTRATA_EXPERIMENTAL_SM60=ON
  cmake --build build-sm60 -j $(nproc)
  ```
- **On top of `looped-qwen38-iq3s/strata-0.2.11-p100-looped-full.patch`:**
  ```bash
  git apply "/path/to/P100-Strata-Special-Kernels/qwen38-strata-0.2.11-dec11/patches/strata-0.2.11-dec08-dec11-incremental.patch"
  ```
- **Direct on pristine Strata `0.2.11`:**
  ```bash
  git apply "/path/to/P100-Strata-Special-Kernels/qwen38-strata-0.2.11-dec11/patches/strata-0.2.11-p100-dec11-full.patch"
  ```
