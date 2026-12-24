# Mistral 5 NemoChonk Nano 95B `UD-Q8_K_XL` on Tesla P100 (`sm_60`) — Plug-and-Play

Complete plug-and-play Tesla P100 (`sm_60`) setup for **[unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) (`UD-Q8_K_XL`)** + **`Q8_0` MTP drafter** + **Pixtral CPU vision (`mmproj-F16.gguf`)** at **256K Elastic VMM context (`262,144` tokens)** with Strata Web Chat and `llama-swap`.

Built on **[RubenTorney/Strata](https://github.com/RubenTorney/Strata)** (`feat/nemochonk-nano-95b`) and **[Niko1221/Strata](https://github.com/Niko1221/Strata)** — full credit to Niko and Ruben for the Strata engine and NemoChonk bring-up, Unsloth for `UD-Q8_K_XL` / `Q8_0` MTP / `mmproj-F16`, and Mistral AI for `NemoChonk-Nano-95B-A7B-Preview`.

## Performance Summary (Baseline → Final on 1× Tesla P100 + Xeon E5-2697 v3)

| Configuration | Decode (`tg`) | Long Prefill (`pp`) | Context |
| --- | --- | --- | --- |
| **Starting baseline** | ~27 tok/s | ~180 tok/s | 131K |
| **Final `UD-Q8_K_XL` (18K prompt, 128 gen)** | **43.27–47.00 tok/s** | **534.31–581.77 tok/s** | **256K Elastic** |
| **Final `UD-Q8_K_XL` (32K prompt, 16K gen)** | **49.15 tok/s** (87.4% MTP) | **570.67 tok/s** | **256K Elastic** |
| **OpenCode `temperature=1.0` coding (`1.8K` gen)** | **50.76 tok/s** (73.0% MTP) | **534.31 tok/s** (`--chunk 2048`) | **256K Elastic** |

See [`REPORT.md`](REPORT.md) for the full optimization breakdown and benchmark tables.

---

## Requirements

- **GPU:** NVIDIA Tesla P100 (`sm_60`, 16 GiB HBM2)
- **CPU / RAM:** x86_64 CPU with AVX2 + FMA, **64+ GiB RAM** (125 GiB recommended; `46.22 GiB` pinned for MXFP4 host experts)
  - Confirmed by test 2026-12-24: both `UD-Q4_K_XL` and `UD-Q8_K_XL` need 64+ GB host RAM;
    a 32 GB machine is OOM-killed (`SIGKILL`) during weight loading.
- **CUDA:** CUDA **12.9** (CUDA 13+ dropped `sm_60`)
- **Systemd / ulimit:** `LimitMEMLOCK=infinity` in your `strata.service` so `STRATA_NC_PIN_HOST_ARENA=1` can pin the 46.2 GiB expert arena

---

## 1. Download the Model Files

From **[unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF)**, download into `/mnt/models/strata-data/nemochonk-nano-95b/`:

- `UD-Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf`
- `UD-Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00002-of-00002.gguf`
- `UD-Q8_K_XL/tekken.json` (tokenizer from `mistralai/NemoChonk-Nano-95B-A7B-Preview` / Unsloth)
- `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (Unsloth Q8_0 MTP drafter)
- `mmproj-F16.gguf` (optional, for Pixtral CPU vision)

---

## 2. Build `strata-nemochonk` (Vendored Engine — Recommended)

You no longer need to clone `RubenTorney/Strata` or apply the patch manually. A pre-patched, self-contained source tree is vendored under [`../engine/nemochonk/`](../engine/nemochonk/):

```bash
cmake -S engine/nemochonk/engine/src/nemochonk -B build-nemochonk-sm60 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=60
cmake --build build-nemochonk-sm60 -j $(nproc)
```

*(Serve via `engine/nemochonk/terminal/serve/server.py` with `PYTHONPATH=engine/nemochonk/terminal`.)*

### Legacy Patch Reference

```bash
git clone -b feat/nemochonk-nano-95b https://github.com/RubenTorney/Strata.git Strata-nemochonk
cd Strata-nemochonk
git checkout a4ef6f0
git apply /path/to/P100-Strata-Special-Kernels/nemochonk-95b-ud-q8-k-xl/patches/strata-nemochonk-p100-ud-q8-k-xl.patch

cmake -S engine -B build-nemochonk-sm60 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/home/test/cuda-12.9/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=60 \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_BUILD_TESTS=OFF
ninja -C build-nemochonk-sm60 strata-nemochonk -j $(nproc)
```

*(Note: standalone copies of all modified/added source files are also included in [`src/`](src/) for easy inspection or manual cherry-picking, and [`build-flags.txt`](build-flags.txt) documents the optional CPU `strata-vision-pixtral` build.)*

---

## 3. Configure & Run (Plug-and-Play)

1. Copy [`run/nemochonk-nano-95b-ud-q8-k-xl.json`](run/nemochonk-nano-95b-ud-q8-k-xl.json) to `/mnt/models/strata/run/nemochonk-nano-95b-ud-q8-k-xl/nemochonk-nano-95b-ud-q8-k-xl.json` and adjust paths if your directories differ.
2. Copy [`bin/strata-launch-nemochonk`](bin/strata-launch-nemochonk) and [`bin/strata-drop-cache`](bin/strata-drop-cache) to `~/.local/bin/` (`chmod +x`).
3. Add [`llama-swap/nemochonk-entry.yaml`](llama-swap/nemochonk-entry.yaml) to your `llama-swap` config (or use the root [`../llama-swap-config.yaml`](../llama-swap-config.yaml)).

### Key Tuned Settings in `nemochonk-nano-95b-ud-q8-k-xl.json`
- `--ctx 262144 --elastic 1 --kv-init 4096`: CUDA VMM Elastic VRAM — starts with 4K KV mapped and dynamically grows up to 256K (`2.81 GiB` max total KV across all 9 DSA layers), seamlessly spilling evicted MoE experts back to the `46.22 GiB` RAM pool without ever hitting a KV OOM.
- `--mtp 1 --mtp-depth 2 --promote 0 --chunk 4096 --vram-reserve-gb 0.22`
- `STRATA_NC_HGEMM_SM60=1`, `STRATA_NC_MOE_HGEMM_MIN=8`, `STRATA_NC_CPU_Q8=1`, `STRATA_NC_BF16_AS_F16=1`, `STRATA_NC_PIN_HOST_ARENA=1`
- `fit_max_tokens: true` (prevents HTTP 400 `max_tokens` overflows in OpenCode long sessions)

### Host-RAM Multi-Conversation Cache & Image Prefix Reuse (2026-12-18)
- **Image prefix-cache fix**: `nc_img_token_tag()` in `nc_engine.hpp` hashes each BF16 image embedding row into `[0x40000000, 0x7FFFFFFF]` (32-bit FNV-1a) instead of storing `-1` in `active_tokens_` / `kv_tokens`, so prefix checkpoints and `reuse_prefix()` continue working after image turns while still invalidating when an image changes at the same position.
- **Host-RAM conversation cache** (matching Qwen4's flags):
  - `--conversation-cache-mib 16384` (0 = off)
  - `--conversation-cache-slots 8`
  - `--conversation-cache-min-tokens 1024`
- Parks active DSA KV (`k`/`v`/`idx_k`), MTP KV, GDP conv+SSM states, and `saved_last_h` into host RAM on conversation switch (LRU eviction by slot count and byte budget), and restores transparently with elastic VMM (`ensure_kv_mapped`).
- Emits the standard `strata serve: conversation cache: parked/restored ...` stderr lines and `conversation_cache_mib`/`conversation_cache_slots` in `INFO` so Strata Monitor UI & Prometheus metrics pick it up automatically.
- **Measured on P100 (`sm_60`)**: A→B→A→B multi-turn switch (~1,349 tokens each): cold prefill `2,259 ms` → RAM restore `5.3 ms` (`59.5 ms` total prompt, **38× faster**), `~42 MiB` RAM per 1.3K-token snapshot.

See the Field Notes in `../nemochonk-95b-ud-q4-k-xl/README.md`: IQ2-family trunks mis-dequantize on sm_60 (garbled output), and the unsloth mmproj exports lack tensors the bundled vision encoder requires.
