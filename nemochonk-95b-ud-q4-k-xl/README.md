# Mistral 5 NemoChonk Nano 95B `UD-Q4_K_XL` on Tesla P100 (`sm_60`)

Plug-and-play Tesla P100 (`sm_60`) bundle for **[unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) (`UD-Q4_K_XL`)** + **`Q8_0` MTP drafter** + **Pixtral CPU vision (`mmproj-F16.gguf`)** at **256K Elastic CUDA VMM context (`262,144` tokens)**.

## What's New Over `nemochonk-95b-ud-q8-k-xl/`

- **Lossless Native `Q8_0` -> `Q8_P` Repacking** (`nc_engine.cu`): `upload_repacked_q8_0_to_q8p()` wired into `gguf_upload_linear()` and `gguf_try_upload_linear_stacked()`, eliminating unaligned `Q8_0` linear layers (`KQ_lin=0`) and enabling the 128K draft-vocab shortlist (`draft_vocab_tekken_128k.bin`) on `UD-Q4_K_XL` and the `Q8_0` MTP drafter.
- **Scratch Aliasing** (`nc_engine.cu`): aliases `g.d_shared_inter` onto `g.d_moe_inter` (saves 16 MiB VRAM).
- **Pascal `sm_60` `HFMA2` + `PRMT` Planar GEMV** (`nc_kquant_kernels.cu`): `k_q8p_gemv_t`, `k_q8p_gemv_indexed_t`, and `k_q4p_gemv_t` use `__byte_perm` + `0x6400` FP16 magic-bias unpacking with `__hfma2` (`__launch_bounds__(128, 8)`), removing Pascal's 1/4-rate `I2F.F32.S8` XU-pipe bottleneck.
- **Opt-In Planar `Q4_P` Trunk Mode (`STRATA_NC_TRUNK_Q4=2`)** (`nc_gguf.hpp`, `nc_kernels.cuh`, `nc_kquant_kernels.cu`, `nc_engine.cu`):
  - Adds `NcQuantType::Q4_P` (256B-aligned split-half 4-bit `qs` + FP16 block scales `d`), `k_q4p_gemv_t`, and `k_dequant_q4p`.
  - With `STRATA_NC_TRUNK_Q4=2` and `STRATA_NC_TRUNK_Q4_PROTECT_EDGES=2`, edge blocks (`blk.0`, `blk.39`), `output.weight`, `ssm_alpha`/`ssm_beta`, `indexer.*`, `ffn_latent_*`, routers, and MTP (`blk.40`) stay at `Q8_P`/`F16`.
  - Drops dense VRAM from `5.09 GiB` to **`3.50 GiB`**, raising VRAM expert slots from `105/512` (20.5%) to **`123/512` (24.0%, 3,567/14,848 experts)**.
- **CPU AVX2 Phase-5 Coarsening** (`nc_cpu_mxfp4.cpp`): `BLK_CHUNK = 2` (64 rows per atomic pop) + tuned `--cpu-threads 16` on the 14-core Xeon.
- **Unit Tests** (`nc_unit_test.cpp`): adds `test_q4p_gemv_and_dequant()` (`M=1,3,6,8,10,20`).

## Measured Performance (Tesla P100 16GB, `temp=1.0`, `top_p=1.0`, `min_p=0.005`, warm `eprof`)

| Config | Dense VRAM | Expert Slots | `pp=512` | `tg=160` (`pp=512`) | `pp=2048` | `tg=160` (`pp=2048`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `UD-Q8_K_XL` pre-patch baseline | 5.09 GiB | 105/512 (20.5%) | 381.3–392.7 tok/s | 64.58 / 65.31 tok/s | — | — |
| `UD-Q8_K_XL` post-patch (`HFMA2` `Q8_P` + `BLK_CHUNK=2`) | 5.09 GiB | 105/512 (20.5%) | 382.9–393.5 tok/s | 66.24 / 70.04 tok/s | — | — |
| `UD-Q4_K_XL` (`STRATA_NC_TRUNK_Q4=2`, `--cpu-threads 16`) | **3.50 GiB** | **123/512 (24.0%)** | **388.4–397.9 tok/s** | **65.56 / 71.75 tok/s** | **597.9–612.9 tok/s** | **77.36 / 77.60 tok/s** |

Live `llama-swap` `/v1/chat/completions` check: `66.5 tok/s` on a cold 28-token prompt (`30/34` draft tokens accepted, `88.2%`).

## Unit Test Parity (`nc_unit_test`)
- `[PASS] Q8_P GEMV & Prefill Dequant`: `cos_f32=0.9999999` (`M=1..10`)
- `[PASS] Q4_P GEMV & Prefill Dequant`: `cos_f32=0.9999999` (`M=1..10`), `cos_f32=0.9999947` (`M=20`)
- `[PASS] CPU Sparse Col-W2 Parity`: `cos=0.9999920`

## Build From Vendored Engine (Recommended)

Commit `159bb7572218d2929e2542afa9ca34e93aa171c7` was a local commit on `feat/nemochonk-nano-95b` that is not published on `RubenTorney/Strata`. Use the pre-patched, self-contained source tree in [`../engine/nemochonk/`](../engine/nemochonk/) instead:

```bash
cmake -S engine/nemochonk/engine/src/nemochonk -B build-nemochonk-sm60 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=60
cmake --build build-nemochonk-sm60 -j14
```

## Apply Patch (Legacy Reference)
```bash
git clone https://github.com/RubenTorney/Strata -b feat/nemochonk-nano-95b
cd Strata
git checkout $(cat /path/to/nemochonk-95b-ud-q4-k-xl/BASE-COMMIT.txt)
git apply /path/to/nemochonk-95b-ud-q4-k-xl/patches/strata-nemochonk-p100-ud-q4-k-xl.patch
cmake -S engine/src/nemochonk -B build-nemochonk-sm60 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=60
cmake --build build-nemochonk-sm60 -j14
```

## Field Notes (2026-12-24, Tesla P100 16 GB + 32 GB DDR4, Docker)

- **IQ2-family trunks (e.g. `UD-IQ2_XXS`) do not work.** The engine loads and reports READY, but
  generations collapse into real-token gibberish loops; identical with `--mtp 0` and with the
  `STRATA_NC_TRUNK_Q4*` env lines removed. The sm_60 kernels in this bundle are verified for the
  `UD-Q4_K_XL` / `UD-Q8_K_XL` trunks only; the generic IQ2 path mis-dequantizes. Skip IQ2 quants.
- **The unsloth `mmproj-F16.gguf` / `mmproj-BF16.gguf` (repo created 2026-12-18) are incompatible
  with the bundled vision encoder.** That export has no `v.patch_embd.bias`, `v.position_embd.weight`,
  `v.post_ln.*` or `v.deepstack.*` tensors, and the encoder aborts with `the vision projector lacks
  the tensor v.patch_embd.bias`; the model then runs text-only. No older compatible revision exists
  (the repo's whole history is 2026-12-18..19). Vision for nemochonk is therefore unavailable for now.
- **64+ GB host RAM is required** (measured 2026-12-24): the 95B trunks simply do not fit a 32 GB
  box — the engine is OOM-killed (`SIGKILL`) during weight loading. On 32 GB machines use the Qwen4
  bundles, which fit comfortably.
