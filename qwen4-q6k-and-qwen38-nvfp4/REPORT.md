# Qwen4-35B-A3B (`QUASAR-QAT Q6_K`) & Qwen3.8-Flash-Next (`NVFP4-GPTQ`) — Dec 8–16, 2026 Engineering Report

Hardware: 1× NVIDIA Tesla P100-PCIE-16GB (`sm_60`, 1328/715 MHz), Intel Xeon E5-2697 v3 (14C/28T Haswell AVX2), 125 GiB RAM, CUDA 12.9.

---

## 1. Summary of New Kernels & Engine Changes (Dec 8–16, 2026)

1. **Pascal `sm_60` `NVFP4` (`type == 40`) XMAD Grouped Experts (`kq_expert_sm60.cuh`) + Prefill Dequant (`iq_kernels.cu`):**
   - `eval_nvfp4_row` + `gu_kernel_xmad<40>` (fused gate+up+SwiGLU+`q8_1` with `tail_off` `s_gate`/`s_up`) and `down_b32_kernel_xmad<40>` (shared-memory `kUe4m3` LUT + XMAD + `s_down`), plus `down_b32_kernel_xmad<7>` (`Q5_1` down).
   - `dequant_nvfp4_flat_f16_kernel` & `dequant_nvfp4_gu_f16_kernel` (`uint4` / `__half2` coalesced FP16 prefill dequant).
2. **L1D-Prepacked 2-Row AVX2 `NVFP4` CPU Expert Kernels (`nvfp4_avx2.cpp`):**
   - `Acts` pre-packs `Q8_0` blocks and scales into `[b * NT + t]` L1D-contiguous buffers; `row2_dot<NT>` (`NT <= 3`) evaluates 2 rows per pass with software prefetching.
3. **Mapping-B `LDG.128` XMAD `Q6_K` GPU Experts + Coalesced `Q6_K` Dequant (`kq_expert_sm60.cuh`, `iq_kernels.cu`):**
   - Dedicated `gu_q6k_kernel_sm60` and `down_q6k_512_kernel_sm60` using 16B `LDG.128` + funnel-shift into per-warp smem buffers + XMAD.
   - Rewrote `dq_q6_k` for 1 warp = 1 `block_q6_K` with coalesced `uint4` / `__half2` stores (`dequant_q6k_flat_f16_kernel`, `dequant_q6k_gu_f16_kernel`).
4. **Generalized `sm_60` `HFMA2` FlashDecoding Split-K `int8` Decode Attention for `G=8` & `G=12` (`qsa_attn_sm60.cuh`, `qsa_decode_attn.cu`):**
   - Added `reduce12_16` half-warp reduce-scatter and templated `attn_split_q8_sm60_kernel<kG, TILE_C>` / `attn_merge_sm60_w32_kernel<kG, TILE_C>` to cover both `G=8` (Qwen4) and `G=12` (Qwen3.8-Flash-Next).
5. **Generalized `sm_60` `HFMA2` `[qs | d]` Hyper-Connections for `LR=320, Q8_KC=640` (`fused_gr.cu`):**
   - Generalized `gr_down_q8p_hfma2_sm60_kernel` and `gr_up_q8p_hfma2_sm60_kernel` (`STRATA_GR_Q8_SM60=12/13`) to handle both Qwen4 (`LR=256, Q8_KC=1024`) and Qwen3.8-Flash-Next (`LR=320, Q8_KC=640`).
6. **`sm_60` `HFMA2` In-Place `Q8_0` Dense / LM-Head GEMV (`q8_sm60.cuh`):**
   - Added `kernel_hfma2` (`STRATA_Q8_SM60_HFMA2`, default on `sm_60`) with `PRMT+HSUB2` `int8 -> half2` conversion and `__hfma2`, plus `tile_b <= 32768`.
7. **Activation-Packed Multi-Token AVX2 `Q6_K` / `Q4_K` / `Q5_1` CPU Experts (`kq_dots_avx2.{hpp,cpp}`, `kq_avx2.cpp`, `native_expert.cpp`, `iq_avx2.cpp`):**
   - Pre-packed 2-row `NT=1..8` AVX2 kernels `q6_k_gu_rows_avx2`, `q6_k_rows_avx2` (~56 GB/s), `q5_1_rows_avx2`, `q4_k_gu_rows_avx2`, `q4_k_rows_avx2`, plus 4-way unrolled `q8k_quant_avx2` using `_mm256_sad_epu8`.
8. **MTP `HC_Q8` Slab, Penalty-Aware Argmax Drafting, Faster Coupled Sampling & `STRATA_ZERO_ATTN_HEADS` (`mtp.cpp`, `native_dense.cpp`, `sampler.cu`, `verify_kernels.cu`, `generate.cpp`, `dequant_bf16.cu`, `shared_expert.cu`):**
   - `STRATA_MTP_HC_Q8` packs the 6 MTP HC projections (`12.8 MiB`) into `Q8_0` `[qs|d]`.
   - `STRATA_MTP_PENALTY=1` (`STRATA_MTP_PENALTY_TEMP=0.88`) applies sampling penalties before argmax; `coupled_split_part_kernel` reads request `top_k` on device (~3× faster draft step); `STRATA_SPEC_PROB_MIN_P=0.75` sets probabilistic draft threshold.
   - `STRATA_ZERO_ATTN_HEADS=39:9,12` masks degenerate `attn_output.weight` heads at load time (`native_dense_zero_heads_test` added).
   - Multi-GPU `--layer-split` + `--draft dflash2` deferred-draft fix (`engine/src/program/generate.cpp`): routes `df2_deferred` `df2.context()` and `df2.draft()` calls through `df2_win_taps(dfr_n, err)` instead of `ver.tap_dev()` (fixing `dflash2: the taps buffer moved after capture` when `STRATA_DF2_LOOKUP_SKIP>0` triggers on 2+ GPUs).
   - `dequant_wide_on()` enabled on `sm_60`, `gdn_ab_body` `n == 2048` unroll, and `native_swiglu_quantize_q8_1` wired in `shared_expert.cu`.

---

## 2. Measured Benchmarks

### 2.1 Qwen4-35B-A3B `QUASAR-QAT Q6_K` + Dec 7 MTP (`rt-iq4nl`), 256K Context (Dec 13, 2026)

| Case | `q6k-final-greedy` | `q6k-final-sampled-rp105` (`rp=1.05`) | `q8-head2head-greedy` (`Q8_0` ref) |
| --- | ---: | ---: | ---: |
| First answer, code (500 tok) | `130.7 tok/s` (`73.7%` acc) | `134.3 tok/s` (`75.9%` acc) | `114.7 tok/s` (`75.2%` acc) |
| Code (500 tok) | `136.3 tok/s` (`71.7%` acc) | `119.1 tok/s` (`64.5%` acc) | `115.0 tok/s` (`71.6%` acc) |
| Prose — floor (500 tok) | `89.3 tok/s` (`52.1%` acc) | `88.6 tok/s` (`51.8%` acc) | `86.0 tok/s` (`60.8%` acc) |
| Thinking ON, code (700 tok) | `124.1 tok/s` (`71.5%` acc) | `107.3 tok/s` (`67.3%` acc) | `115.5 tok/s` (`75.2%` acc) |
| ~10K prompt (`8,982` in / `400` dec) | `109.9` dec (`1,081.0` pp) | `119.7` dec (`1,074.8` pp) | `99.8` dec (`1,066.1` pp) |
| ~18K prompt (`16,049` in / `400` dec) | `139.6` dec (`1,179.0` pp) | `129.2` dec (`1,176.9` pp) | `113.1` dec (`1,169.2` pp) |
| **Summary (Floor / Med / Avg / Max)** | **89.3 / 130.7 / 121.6 / 139.6** | **88.6 / 119.7 / 116.4 / 134.3** | **86.0 / 114.7 / 107.4 / 115.5** |

### 2.2 Qwen3.8-Flash-Next `NVFP4-GPTQ` + `DFlash2` (`q4_0-selq4.pack`), 256K Context (Dec 15–16, 2026)

- **Quality vs `UD-Q5_K_XL`:** `91.21%` top-1, `0.0718` KL (`3.913` PPL).
- **Speed (`llama-swap` benchmark):** `55.6 tok/s` avg (`45.8–66.6 tok/s`, `58.9` med), `~450–534 tok/s` long prefill, `3,388–3,390` VRAM expert slots.
- **Dec 16 6-case `bench_both.py` (`baseline_qwen38.json`, `--spec 6 --draft-conf 0.65`, `63.5%–68.0%` expert cache hit):**
  - `code_greedy`: `50.9 tok/s` (`79.9%` draft acc)
  - `prose_greedy`: `48.7 tok/s` (`81.9%` draft acc)
  - `think_code_greedy`: `48.4 tok/s` (`78.0%` draft acc)
  - `long5k_greedy` (`6,472` tokens): `46.6 tok/s` dec, **`510.2 tok/s`** prefill (`84.4%` draft acc)
  - `code_sampled`: `58.1 tok/s` (`81.0%` draft acc)
  - `prose_sampled`: `47.4 tok/s` (`77.6%` draft acc)
  - **6-Case Summary:** `46.6` floor / `48.5` med / `50.0` avg / `58.1` max tok/s (and `518.9 tok/s` on a `78,263`-token prompt in live serving logs).
- **Dec 16 `qwen4-q6-k` `bench_both.py` (`post_qwen4.json` with `q8_sm60.cuh` `HFMA2` + coalesced `Q6_K` dequant + `dequant_bf16` `sm_60`):** `89.6` floor / `111.1` med / `107.5` avg / `119.7` max tok/s (`1,066.9 tok/s` 6.5K prefill, up from `baseline_qwen4.json` `107.2` med / `106.5` avg).
- **Dec 16 `qwen4-q6-k` A/B with PR #6/#7 (`B2`: `STRATA_ROPE_TABLE_SKIP=1`, `STRATA_KV_STREAM_FAST=1`, `STRATA_MTP_PRIORITY=1`, `STRATA_MTP_FUSE_HEAD_GR=0`, `STRATA_RESIDENT_PLAN_FAST=1`, `STRATA_PF_FUSE_*=1`, `STRATA_GDN_CONVL2=1`, `--drop-cache`):**
  - `A0` (pre-restore): `93.0` floor / `105.6` med / `104.5` avg / `114.9` max tok/s (`1,066.1 tok/s` prefill, `4,655` slots).
  - `A1` (restored `kq_expert_sm60.cuh`): `91.9` floor / `115.6` med / `109.4` avg / `119.8` max tok/s (`1,066.5 tok/s` prefill, `4,655` slots).
  - **`B2` (deployed):** **`95.8`** floor / `111.8` med / **`113.0`** avg / **`131.4`** max tok/s (**`1,102.3 tok/s`** prefill, **`4,681` VRAM slots**).
- **Dec 16 `qwen3.8-fn-nvfp4` A/B with PR #6/#7 (`Q38-B`: `STRATA_ROPE_TABLE_SKIP=1`, `STRATA_KV_STREAM_FAST=1`, `STRATA_RESIDENT_PLAN_FAST=1`, `STRATA_PF_FUSE_*=1`, `STRATA_GDN_CONVL2=1`, `--drop-cache`):**
  - `Q38-A` (baseline): `43.4` floor / `50.4` med / `50.8` avg / `59.0` max tok/s (`513.4 tok/s` prefill, `3,363` slots).
  - **`Q38-B` (deployed):** **`45.4`** floor / **`50.5`** med / **`51.0`** avg / **`59.9`** max tok/s (**`523.7 tok/s`** prefill, **`3,387` VRAM slots**).
