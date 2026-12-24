# Qwen4-35B-A3B (`UD-Q4_K_XL`, `UD-Q6_K_XL`, & `Q8_0`) + DFlash2 + Engram on Tesla P100 (`sm_60`) — Plug-and-Play Strata Patch Bundle

Custom Tesla P100 (`sm_60`, Pascal GP100) CUDA kernels, Qwen4 DFlash2 engine port + GP100 18.7-TFLOPS `HFMA2` DFlash2 GEMM, `Q4_0` 44.5 MiB draft head, bit-exact multi-token AVX2 `Q6_K` & `Q8_0` CPU kernels, Pascal `sm_60` XMAD `Q8_0` / `IQ2` / `IQ3` GPU expert kernels, pre-trained 40×256 expert routing profile, tuned runtime configs for **`UD-Q4_K_XL`**, **`UD-Q6_K_XL`**, and **`Q8_0`**, and a one-command plug-and-play installer for **[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)** on **[Niko1221/Strata](https://github.com/Niko1221/Strata) (`v0.2.25`, `q4_lite`)** at **full 256K context (`262,144` tokens)** with **engram locked in RAM**, **[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** speculative drafting, and **CPU vision** — reaching **~108–109 tok/s average** for Q4/Q6 and **~104.4 tok/s greedy avg (~79.7–121.8 tok/s, ~1,073–1,180 tok/s long prefill)** for full lossless **`Q8_0`** on a single 16 GB Tesla P100!

> **Credits & Acknowledgments**
>
> - **All core engine architecture, `q4_lite` geometry, KV streaming, DFlash2 runtime, own-tower CPU vision, and Qwen4-35B-A3B support are built by Niko ([Niko1221/Strata](https://github.com/Niko1221/Strata))** — including upstream PRs `#7774`, `#7782`, `#7783`, and `#7786` bundled cleanly here for `v0.2.25`. This repository adds Pascal `sm_60` XMAD/HFMA2 kernels, the Qwen4 DFlash2 port + `prefill.cpp` `block-input` prompt taps, `STRATA_DF2_HFMA2=1` GP100 FP16 GEMM, `STRATA_DF2_HEAD_Q4=1` `Q4_0` draft head, bit-exact multi-token AVX2 `Q6_K` & `Q8_0` (`STRATA_KQ256=1`), GPU `Q6_K NCM=4` + `Q8_0` + `IQ2/IQ3` `sm_60` kernels, coalesced `__half2` FP16 `Q8_0` prefill dequant, the `G=8` `qsa_pattn.cu` fix, `native_router_topk(256, 8)` wiring, and tuned P100 presets on top of Niko's Strata engine.
> - **Quantized GGUF weights, standalone `Q8_0` engram table, and `mmproj-F16.gguf`:** [Unsloth (`unsloth/Qwen4-35B-A3B-GGUF`)](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).
> - **Qwen4-35B-A3B DFlash2 drafter weights:** [RadixArk (`RadixArk/Qwen4-35B-A3B-Dflash2`)](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).
> - **Base model:** Qwen Team (`Qwen4-35B-A3B`).

---

## Headline Results (1× Tesla P100-PCIE-16GB + Xeon E5-2697 v3, 256K Context)

Measured on the 6-case 256K-context suite (`--max-context 262144 --kv int8 --kv-resident 20480`, engram locked in RAM via `--ple-io ram`, CPU vision loaded, `1328/715 MHz` locked clocks, `q4_0-selq4.pack`, `--spec 8 --draft-conf 0.45`, `STRATA_DF2_HFMA2=1`, `STRATA_DF2_HEAD_Q4=1`, `STRATA_KQ256=1`, `--prefill auto:16384`):

### `UD-Q4_K_XL` & `UD-Q6_K_XL` (Default Sampling, `Q8_0` Engram in RAM, `--vram-reserve-mib 448`)

| Benchmark Case | Stock Strata `q4_lite` (`UD-Q4_K_XL`) | **`UD-Q4_K_XL` + DFlash2 + Q8 Engram (this bundle)** | **`UD-Q6_K_XL` + DFlash2 + Q8 Engram (this bundle)** |
| --- | ---: | ---: | ---: |
| First answer, code (500 tok) | `65.7 tok/s` | **`131.3 tok/s`** | **`119.1 tok/s`** |
| Code (500 tok) | `66.0 tok/s` | **`118.0 tok/s`** | **`132.9 tok/s`** |
| Creative prose — floor (500 tok) | `54.9 tok/s` | **`81.0 tok/s`** | **`74.5 tok/s`** (`77.5` @ 384 MiB reserve) |
| Thinking ON, code (700 tok) | `63.2 tok/s` | **`117.0 tok/s`** | **`124.0 tok/s`** |
| ~10K-token prompt (8,982 tok / 400 dec) | `60.5` dec (`741` pp) | **`95.1` dec (`1,085.1` pp)** | **`90.4` dec (`1,078.1` pp)** |
| ~18K-token prompt (16,049 tok / 400 dec) | `64.3` dec (`766` pp) | **`110.0` dec (`1,186.0` pp)** | **`106.3` dec (`1,180.7` pp)** |
| **6-Case Summary** | **54.9 floor / 64.3 med / 62.4 avg** | **81.0 floor / 117.0 med / 108.7 avg / 131.3 max** | **74.5 floor / 119.1 med / 107.9 avg / 132.9 max** |
| Resident VRAM Expert Cache | — | `5,548 / 10,240` (54.2%, 93.2–95.5% hit) | `4,428 / 10,240` (43.2%, 86.8–92.4% hit) |
| System RAM Used (with `Q8_0` engram in RAM) | ~44 GiB | ~55 GiB | ~63 GiB |

### Full Lossless `Q8_0` vs `UD-Q6_K_XL` (Deterministic Greedy `temperature=0`, `BF16` Engram in RAM)

| Benchmark Case | `UD-Q6_K_XL` (Greedy Baseline) | `Q8_0` Stock (No New Q8 Kernels) | **`Q8_0` Optimized (AVX2 + `sm_60` XMAD + `vr32`)** | Q8 Opt vs Q6_K_XL |
| --- | ---: | ---: | ---: | ---: |
| First answer, code (500 tok) | `130.4 tok/s` | `114.8 tok/s` | **`117.6 tok/s`** | -9.8% |
| Code (500 tok) | `130.2 tok/s` | `115.6 tok/s` | **`121.8 tok/s`** | -6.5% |
| Creative prose — floor (500 tok) | `77.8 tok/s` | `76.2 tok/s` | **`79.7 tok/s`** | **+2.4% faster** |
| Thinking ON, code (700 tok) | `120.3 tok/s` | `109.2 tok/s` | **`113.2 tok/s`** | -5.9% |
| ~10K-token prompt (8,982 tok / 400 dec) | `88.9` dec (`1,078.4` pp) | `87.3` dec (`1,069.4` pp) | **`93.4` dec (`1,072.9` pp)** | **+5.1% dec / -0.5% pp** |
| ~18K-token prompt (16,049 tok / 400 dec) | `109.6` dec (`1,180.9` pp) | `103.2` dec (`1,178.7` pp) | **`100.5` dec (`1,179.6` pp)** | **-8.3% dec / -0.1% pp** |
| **6-Case Summary** | **77.8 floor / 120.3 med / 109.5 avg** | **76.2 floor / 109.2 med / 101.0 avg** | **79.7 floor / 113.2 med / 104.4 avg** | **-4.6% avg (+2.4% floor)** |

*(Current production `run/qwen4-35b-q8_0.json` switches `Q8_0` to Unsloth's **Dec 7 MTP** `rt-iq4nl` + `STRATA_Q8_INPLACE=1` + `STRATA_GR_Q8_SM60=12` + pipelined `LDG.128` experts + `STRATA_ATTN_SM60_HFMA2=1` + `STRATA_SELECT_LONG_AT=0` + `--vram-reserve-mib 256` → `3,430 / 10,240` VRAM slots, ~`144 MiB` free VRAM past `128K+` context, `0` graph recaptures.)*

### Drafter Comparison: Original MTP (Dec 4) vs RadixArk DFlash2 vs Dec 7 Unsloth MTP (`IQ4_NL` + `Q4_0`)

All tests on 1× Tesla P100 (`1328/715 MHz`), `256K` context (`int8` KV streaming), 6-case `256K` suite:

| Setup | Quant / Mode | Floor (Prose) | Median | 6-Case Avg | Max | ~10K Prompt Dec | ~18K Prompt Dec | Draft Acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Original MTP (Dec 4, Q8 engram)** | `UD-Q4_K_XL`, sampled | `82.5` | `103.8` | `99.0 tok/s` | `106.7` | `90.8` | `103.7` | `73.2%` |
| **RadixArk DFlash2 (Q8 engram)** | `UD-Q4_K_XL`, sampled | `81.0` | `117.0` | `108.7 tok/s` | `131.3` | `95.1` | `110.0` | `66.7%` |
| **RadixArk DFlash2 (BF16 engram + new kernels)** | `Q8_0`, greedy | `81.1` | `114.6` | `104.8 tok/s` | `122.4` | `93.1` | `102.3` | `71.9%` |
| **RadixArk DFlash2 (BF16 engram + new kernels)** | `Q8_0`, sampled | `80.4` | `116.6` | `104.2 tok/s` | `121.6` | `90.4` | `97.5` | `69.8%` |
| **Dec 7 Unsloth MTP `rt-iq4nl` (`--spec 6 --spec-min-p 0.70`)** | **`Q8_0`, greedy** | **`82.8`** | `110.8` | **`107.6 tok/s`** | `119.9` | **`105.9`** | **`119.9`** | `71.7%` |
| **Dec 7 Unsloth MTP `rt-iq4nl` (`--spec 6 --spec-min-p 0.70`)** | **`Q8_0`, sampled** | **`82.2`** | **`116.6`** | **`106.8 tok/s`** | `120.1` | **`98.9`** | **`120.1`** | `71.9%` |

- **Takeaway:** On `Q8_0`, switching from `DFlash2` to Unsloth's **Dec 7 MTP (`IQ4_NL` + `--mtp-q4 all`)** raised the 6-case average (`104.8 → 107.6 tok/s` greedy, `104.2 → 106.8 tok/s` sampled), lifted prose floor (`80.4 → 82.2` / `81.1 → 82.8`), and gave a **+10–23% jump at 10K–18K prompts** (`97.5 → 120.1 tok/s` sampled at 18K, `82.0%` greedy draft acceptance) — making full lossless `Q8_0` + Dec 7 MTP nearly match `UD-Q4_K_XL` + DFlash2 (`107.6 vs 108.7 tok/s`) and beat `UD-Q4_K_XL` + Original Dec 4 MTP (`99.0 tok/s`).
- **Sustained Long-Context Decode (`Q8_0` + Dec 7 MTP + `STRATA_ATTN_SM60_HFMA2=1` + `STRATA_SELECT_LONG_AT=0`):**
  - **64K → 70K** (`64,121` in + `6,144` out): **`95.2 tok/s`** (`94.4` thinking / `97.6` answer, `1,179.8 tok/s` prefill; up from `92.3` before `HFMA2` attention & `SELECT_LONG_AT=0`).
  - **64K → 97K** (`64,250` in + `32,768` out): **`95.7 tok/s`** overall (`93.0` reasoning / `105.0` answer, `70.7%` draft acc, `94.7%` KV VRAM hits).
  - **128K → 130K** (`128,229` in + `2,048` out): **`95.4 tok/s`** (`96.9` thinking with `72.8%` draft acc / `91.1` answer, `93.4%` KV VRAM hits, `1,125.1 tok/s` prefill).

### Quality, Parity & Live Functional Verification
- **Unit parity tests (100% PASS):**
  - `dflash2_q4_parity`: **40/40 PASS**
  - `dflash2_parity` (XMAD `2.242 ms` & `STRATA_DF2_HFMA2=1` `1.988 ms`, **-31.5% DFlash2 GEMM latency**): **7/7 exact token match (`cos 0.999`)**
  - `dflash2_ring_test`: **5/5 scenarios bit-for-bit identical**
  - `kq_dots_avx2_test` & `native_expert_parity` (`q6_K/q6_K`, `q4_K/q6_K`, `q5_K/q5_K`, `q4_K/q5_K`, `iq4_nl/iq4_nl`, **`q8_0/q8_0`**): **0 failures** (`0 / 11,825` `q8_0` token diffs in `kq_dots_avx2_test`; AVX2 `Q6_K` `STRATA_KQ256=1` is 1.54–1.63× faster; AVX2 `Q8_0` `STRATA_KQ256=1` is up to **+107%** faster at `nt=8` (`38.7 GB/s`) and **56.6 GB/s** at `nt=1` on 13 threads; `q8_0/q8_0` GPU `0 / 4,915,200` dequant bit diffs (`0 ulp`), `cpu-gpu 9.91e-08`)
  - `native_dense_parity`, `native_dense_types_parity`, and `qsa_pattn_parity` (468/468 cases, 0 bit diffs across 19.6M outputs): **0 failures**
- **Decode & prompt KL/PPL (`quant_quality.py`, 4,995 positions):**
  - P100 `sm_60` kernels vs stock GPU: **top-1 `93.19%`**, **KL `0.04123`**, **`PPL 6.264`** (vs `6.344` stock GPU / `6.374` stock CPU); exact decode switches `KL 0.00000`; batched prompt path median **`KL 0.00101`**.
- **Live verified through `llama-swap` OpenAI API (`/v1/chat/completions`):**
  - **`qwen4` (`UD-Q4_K_XL` + DFlash2 + `Q8_0` engram):** `147.8 tok/s` (`175/201` drafts accepted)
  - **`qwen4-q6` (`UD-Q6_K_XL` + DFlash2 + `Q8_0` engram):** `123.6–140.7 tok/s` (`166/212` and `107/121` drafts accepted), valid OpenAI XML `tool_calls` (`get_weather`), accurate factual + code outputs
  - **`qwen4-q8` (`Q8_0` + DFlash2 + `BF16` engram):** `102.7–116.1 tok/s` live greedy code decode (`222/325` drafts), valid OpenAI `tool_calls` (`get_weather`), **61,961-token** (`1,184.6 tok/s` prefill) & **77,670-token** (`1,179.6 tok/s` prefill) needle retrieval past the 20,480 resident KV window (`PASS`, `223 MiB` VRAM free, zero graph evictions at `--vram-reserve-mib 192`)
  - **CPU Vision (`mmproj-F16.gguf` + own-tower `strata-vision`):** `120.9 tok/s`, 4-quadrant color test passed
  - **39,129-token needle test (beyond 20,480 resident KV window, exercising 256K RAM KV streaming):** `1,075.5 tok/s` prefill, `94.4 tok/s` decode, exact passkey retrieved (`PASS`)

---

## Requirements

- **GPU:** 1× NVIDIA Tesla P100 16 GB (`sm_60`, Pascal GP100).
- **CUDA Toolkit:** **CUDA 12.x** (tested on **CUDA 12.9**). **Do NOT use CUDA 13+** — NVIDIA dropped `sm_60` support in CUDA 13.
- **CPU & System RAM:** Any AVX2 (or AVX-512) x86_64 Linux CPU with **>= 64 GiB RAM** for `UD-Q4_K_XL` (`~55 GiB` used), **>= 80–96 GiB RAM** for `UD-Q6_K_XL` (`~63 GiB` used), or **>= 96–128 GiB RAM** for `Q8_0` (`~71 GiB` with `Q8_0` engram, `~89 GiB` with `BF16` engram) + 256K int8 KV + 16 GiB conversation cache. (If you have less RAM, pass `--ple-io ssd` or point `--ple-gguf` at a smaller engram file.)
- **Disk space:** **~70–95 GB free** on SSD/NVMe (`UD-Q4_K_XL` shard 1 is 24 GB, `UD-Q6_K_XL` shard 1 is 30.5 GB, `Q8_0` shard 1 is 38.2 GB, shared `Q8_0` engram is 21.8 GB, `RadixArk` DFlash2 pack is 213 MiB, plus split trunk & native pack; you do **not** need shard 2 when using the standalone `Q8_0` engram!).
- **OS packages (Ubuntu/Debian):** `git build-essential python3 python3-venv`.

---

## Quickstart: Build From Vendored Engine (Recommended)

You can skip cloning `Niko1221/Strata` and applying patches—the full pre-patched source tree (including all live P100 `sm_60` updates) is vendored under [`../engine/qwen4/`](../engine/qwen4/):

```bash
cmake -S engine/qwen4/engine -B build-q4lite-sm60 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=60 \
  -DSTRATA_EXPERIMENTAL_SM60=ON
cmake --build build-q4lite-sm60 -j $(nproc)
```

*(Serve via `engine/qwen4/terminal/serve/server.py` with `PYTHONPATH=engine/qwen4/terminal`.)*

## Quickstart: One-Command Plug-and-Play Setup (Legacy Patch Flow)

```bash
git clone https://github.com/zzzprojectpage/P100-Strata-Special-Kernels.git
cd "P100-Strata-Special-Kernels/qwen4 35b a3b patches"

# Install UD-Q4_K_XL + Q8_0 Engram in RAM + RadixArk DFlash2:
./setup_qwen4_p100.sh \
  --quant q4 \
  --strata-dir "$HOME/Strata-qwen4" \
  --data-dir "/mnt/models/qwen4-35b-q4kxl" \
  --cuda-dir "/usr/local/cuda-12.9"

# Or install UD-Q6_K_XL + Q8_0 Engram in RAM + RadixArk DFlash2 (reuses built engine!):
./setup_qwen4_p100.sh \
  --quant q6 \
  --strata-dir "$HOME/Strata-qwen4" \
  --data-dir "/mnt/models/qwen4-35b-q6kxl" \
  --cuda-dir "/usr/local/cuda-12.9"

# Or install full lossless Q8_0 + Q8_0 Engram in RAM + Dec 7 Unsloth MTP (IQ4_NL + Q4_0, default for q8):
./setup_qwen4_p100.sh \
  --quant q8 \
  --strata-dir "$HOME/Strata-qwen4" \
  --data-dir "/mnt/models/qwen4-35b-q8_0" \
  --cuda-dir "/usr/local/cuda-12.9"
```

Useful optional flags for `setup_qwen4_p100.sh`:
- `--quant q4|q6|q8` — select `UD-Q4_K_XL` (`q4`, default), `UD-Q6_K_XL` (`q6`), or `Q8_0` (`q8`).
- `--drafter auto|mtp|dflash2` — select draft model (`auto` uses **Dec 7 Unsloth MTP `rt-iq4nl` (`IQ4_NL` + `--mtp-q4 all`)** for `q8` and `RadixArk` DFlash2 for `q4`/`q6`; pass `--drafter mtp` or `--drafter dflash2` to override).
- `--gpu 0` — GPU index under `CUDA_DEVICE_ORDER=PCI_BUS_ID` (important if you also have a display GPU like a GTX 750 Ti!).
- `--port 8081` — default port written into the generated config and `start_qwen4_<quant>.sh`.
- `--skip-download` — skip Hugging Face downloads if files are already placed under `<data-dir>/models/` and `<data-dir>/dflash2/hf/` (or `<data-dir>/mtp-1207/`).
- `--no-vision` — skip `mmproj-F16.gguf` and `strata-vision` if you only want text.
- `--with-tests` — also compile all CUDA & CPU kernel parity test binaries (including `kv_stream_parity`, `kv_window_parity`, `batch_rows_parity`, `qsa_rows_bench`, `dflash2_q4_parity`, `dflash2_parity`, `dflash2_ring_test`).

> **Tip when installing multiple quants:** You can symlink `<data-dir>/models/engram`, `<data-dir>/dflash2`, and `<data-dir>/models/mmproj-F16.gguf` to your first directory to avoid storing duplicate copies of the 21.8 GB `Q8_0` engram, 213 MiB DFlash2 pack, and vision mmproj.

Start the generated standalone server:

```bash
/mnt/models/qwen4-35b-q4kxl/start_qwen4_q4.sh
# or:
/mnt/models/qwen4-35b-q6kxl/start_qwen4_q6.sh
# or:
/mnt/models/qwen4-35b-q8_0/start_qwen4_q8.sh
```

> **Strongly recommended on Tesla P100:** Lock SM and HBM2 clocks once per boot (or via a systemd service) so the card never downclocks during CPU expert offload:
> ```bash
> sudo nvidia-smi -i 0 -pm 1
> sudo nvidia-smi -i 0 -ac 715,1328
> ```

---

## Manual Step-by-Step Guide

### Step 1: Clone & Patch Strata

- **Option A — Fresh `Niko1221/Strata` `v0.2.25` (commit `781d7d5`):**
  ```bash
  git clone --depth 1 --branch v0.2.25 https://github.com/Niko1221/Strata.git Strata-qwen4
  cd Strata-qwen4
  git apply "/path/to/P100-Strata-Special-Kernels/qwen4 35b a3b patches/patches/strata-0.2.25-qwen4-p100-full.patch"
  ```
- **Option B — Newer `Niko1221/Strata` that already includes Qwen4-35B-A3B (`q4_lite`):**
  Apply ONLY the 30-file P100 + DFlash2 + AVX2 `Q6_K`/`Q8_0` + `sm_60` `Q8_0`/`IQ2`/`IQ3` patch:
  ```bash
  cd Strata-qwen4
  git apply "/path/to/P100-Strata-Special-Kernels/qwen4 35b a3b patches/patches/02-p100-sm60-q4lite-kernels.patch"
  ```
- **Option C — Upgrading an existing checkout:**
  ```bash
  cd Strata-qwen4
  # From 03:
  git apply "/path/to/P100-Strata-Special-Kernels/qwen4 35b a3b patches/patches/04-qwen4-q8-iq-sm60-avx2.patch"
  # From 04:
  git apply "/path/to/P100-Strata-Special-Kernels/qwen4 35b a3b patches/patches/05-qwen4-q8-mtp1207-sm60-hfma2-flashattn.patch"
  ```
  *(Or simply re-run `./setup_qwen4_p100.sh` — it automatically detects which patches are present and applies only the missing ones.)*

### Step 2: Create Python Venv & Build (`sm_60`, CUDA 12.x)

```bash
cd Strata-qwen4
python3 -m venv .venv
.venv/bin/pip install -r terminal/requirements.txt cmake ninja pyyaml huggingface_hub

export PATH="/path/to/cuda-12.9/bin:$PATH"
.venv/bin/cmake -S engine -B build-q4lite-sm60 -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$PWD/.venv/bin/ninja" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="/path/to/cuda-12.9/bin/nvcc" \
  -DCMAKE_CUDA_ARCHITECTURES=60 \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_Q6K_EXPERTS=ON \
  -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_GEOMETRY=q4_lite
.venv/bin/ninja -C build-q4lite-sm60 strata -j "$(nproc)"

# Own-tower CPU vision encoder (needed for Qwen4's qwen4 pre-tokenizer):
.venv/bin/cmake -S terminal/tools/vision -B build-vision -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$PWD/.venv/bin/ninja" \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_PORTABLE=OFF
.venv/bin/ninja -C build-vision strata-vision -j "$(nproc)"
```

### Step 3: Download & Convert Model Weights + `Q8_0` Engram + DFlash2 Pack

```bash
# Example for UD-Q6_K_XL (replace UD-Q6_K_XL / ud-q6kxl / q6kxl with UD-Q4_K_XL / ud-q4kxl / q4kxl for Q4)
DATA_DIR="/mnt/models/qwen4-35b-q6kxl"
mkdir -p "$DATA_DIR/models" "$DATA_DIR/packs" "$DATA_DIR/dflash2/hf"

# 1) Download shard 1 (shard 2 is NOT needed when using the standalone Q8_0 engram!), Q8_0 engram, and mmproj
.venv/bin/hf download unsloth/Qwen4-35B-A3B-GGUF \
  UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
  engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  mmproj-F16.gguf \
  --local-dir "$DATA_DIR/models"

# 2) Download RadixArk Qwen4 DFlash2 drafter
.venv/bin/hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
  config.json model.safetensors \
  --local-dir "$DATA_DIR/dflash2/hf"

# 3) Split 40-layer trunk view (byte-exact slices, no re-quantization)
.venv/bin/python terminal/tools/qwen4_split_gguf.py \
  --gguf "$DATA_DIR/models/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf" \
  --out  "$DATA_DIR/models/qwen4-35b-a3b-ud-q6kxl-trunk40.gguf"

# 4) Pack native weights & tokenizer
.venv/bin/python terminal/tools/iq_pack.py \
  --gguf "$DATA_DIR/models/qwen4-35b-a3b-ud-q6kxl-trunk40.gguf" \
  --out  "$DATA_DIR/packs/ud-q6kxl" --compat-bf16

# 5) Pack DFlash2 into Q4_0 weights + Q4_0 selector codebooks (213 MiB, fastest & lowest VRAM on P100)
.venv/bin/python terminal/tools/dflash2_pack.py \
  "$DATA_DIR/dflash2/hf/model.safetensors" \
  "$DATA_DIR/dflash2/hf/config.json" \
  "$DATA_DIR/dflash2/qwen4-35b-a3b-dflash2.q4_0-selq4.pack" \
  --q4_0 --q4_0-selector

# 6) Copy the included pre-trained 40x256 expert routing profile
cp "/path/to/P100-Strata-Special-Kernels/qwen4 35b a3b patches/profiles/expert-profile-qwen4-40x256.bin" \
   "$DATA_DIR/packs/expert-profile-qwen4-40x256.bin"
```

### Step 4: Configure & Serve

Copy `run/qwen4-35b-q4kxl.json` and/or `run/qwen4-35b-q6kxl.json` and replace `/path/to/Strata-qwen4`, `/path/to/qwen4-35b-q4kxl` (or `q6kxl`), and `/path/to/cuda-12.9` with your paths.

> **Important for custom DFlash2 packs:** Keep `"arch": "qwen4exp"`, `"drafting": "dflash2"`, `"dflash2": {"pack": "...", "family": "qwen4", "tap": "block-input"}`, and `"user_args": ["--spec", "8", "--draft-conf", "0.45"]` in the JSON config so Strata's `terminal/serve/server.py` (`drafting.apply()`) preserves your custom pack path and drafting flags.

- **Under `llama-swap`:**
  1. Copy `bin/strata-launch-qwen4` and `bin/strata-drop-cache` into `~/.local/bin/` and `chmod +x` them.
  2. Add the `qwen4` and/or `qwen4-q6` blocks from `llama-swap/qwen4-entry.yaml` into your `~/.config/llama-swap/config.yaml`.
  3. Restart `llama-swap`.
- **In OpenCode (`~/.config/opencode/opencode.json`):**
  Merge `opencode/qwen4-opencode-snippet.json` under `provider.strata.models` (includes both `qwen4` and `qwen4-q6`, 256K context, text + image, `off`/`low`/`high`/`xhigh`).

### Field-Verified Profile: P100 16GB + 32GB RAM (via Docker image)

`run/qwen4-35b-q4kxl.p100-verified.json` is a field-verified configuration for a **16GB P100 + 32GB DDR4** host (i5-13500H, December 2026), served through the Docker image (`ghcr.io/yvaine2007/strata-p100`). Measured: **~51 t/s decode** (stable across short and long prompts), **~97 t/s prefill cold / ~394 t/s warm** (prompt-cache hit), 0 HTTP errors.

Differences from the default `qwen4-35b-q4kxl.json` (tuned for 16GB VRAM + 32GB RAM):

| Parameter | Default | Verified | Why |
| --- | --- | --- | --- |
| `--spec` | `8` | `6` | Lower speculation depth; stable on 16GB VRAM |
| `--max-context` | `262144` | `131072` | Halves the KV footprint |
| `--kv` | `int8` | `q4_0` | 4-bit KV cache saves VRAM/RAM |
| `--kv-resident` | `20480` | `16384` | Matches the halved context |
| `--ple-io` | `ram` | `direct` | 32GB RAM cannot pin the engram table in RAM; direct SSD reads (the Docker image's `STRATA_PLE_IO=direct` default does the same via the launcher override) |
| `--vram-reserve-mib` | `448` | `128` | Tighter VRAM budget |

Data-file variants proven to work (the engine reads quantization from file content, not filenames — any layout works as long as the JSON paths point at real files): an `AP-Q4_K_XL` trunk40 + pack, an **`IQ4_NL` engram** in place of the default `Q8_0`, and a **`Q8_0` mmproj** in place of `F16`. Keep `--expert-profile-save` pointed at a writable **copy** of the profile (the engine writes routing data back into it).

The verified file's data paths use the Docker mount convention (`/mnt/models/strata-data/...`); outside Docker, replace that prefix with your data root. Engine paths keep the `/path/to/...` placeholders that `docker/path-rules/qwen4.sed` rewrites inside the image.

The verified file also sets a top-level `"host": "0.0.0.0"` so the engine answers on all interfaces inside the container. To reach the chat web UI from other LAN devices, publish the engine port in `docker/docker-compose.yml` (one `"HOST:CONTAINER"` line per port, 10001+ in load order) and recreate the container.

---

## What's Inside This Folder

| Path | Description |
| --- | --- |
| `setup_qwen4_p100.sh` | One-command plug-and-play installer supporting `--quant q4|q6|q8` and `--drafter auto|mtp|dflash2` (auto-defaults `q8` to Unsloth's Dec 7 MTP `IQ4_NL`+`Q4_0`, upgrades existing checkouts, builds engine, converts weights/drafter, renders config & start script) |
| `patches/strata-0.2.25-qwen4-p100-full.patch` | Single combined `-p1` patch against pristine `Niko1221/Strata` `v0.2.25` (`781d7d5`) |
| `patches/01-qwen4-upstream-prs-7774-7782-7783-7786.patch` | Upstream Niko Strata Qwen4 PRs (`#7774`, `#7782`, `#7783`, `#7786`) cleanly bundled |
| `patches/02-p100-sm60-q4lite-kernels.patch` | Complete 32-file P100 `sm_60` bundle (all `sm_60` kernels, DFlash2, `Q8_0` in-place, `HFMA2` FlashDecoding `int8` attention, AVX2 `Q6_K`/`Q8_0`) |
| `patches/03-qwen4-dflash2-hfma2-avx2-q6k.patch` | Incremental 15-file patch adding Qwen4 DFlash2 + GP100 `HFMA2` + `Q4_0` head + AVX2 `Q6_K` + `Q6_K NCM=4` on top of the earlier 14-file P100 patch |
| `patches/04-qwen4-q8-iq-sm60-avx2.patch` | Incremental 8-file patch on top of `03` adding bit-exact multi-token AVX2 `Q8_0` CPU kernels, `sm_60` XMAD `Q8_0` gate/up GPU kernel, coalesced `__half2` `dq_q8_0` prefill dequant, and `sm_60` `IQ2`/`IQ3` kernels |
| `patches/05-qwen4-q8-mtp1207-sm60-hfma2-flashattn.patch` | Incremental 11-file patch on top of `04` adding zero-VRAM `Q8_0` in-place packing + `LDG.128` GEMV (`STRATA_Q8_INPLACE=1`), `STRATA_GR_Q8_SM60=12` packed `HFMA2` HC, pipelined `LDG.128` `Q8_0` GPU experts, and **GP100 `HFMA2` FlashDecoding Split-K `int8` decode attention (`qsa_attn_sm60.cuh`, `STRATA_ATTN_SM60_HFMA2=1`)** |
| `src/qsa_attn_sm60.cuh`, `src/q8_sm60.cuh`, `src/dflash2.cu`, `src/kq_dots_avx2.{hpp,cpp}`, `src/kq_avx2.cpp`, `src/kq_dense_sm60.cuh`, `src/kq_expert_sm60.cuh` | Standalone readable copies of the custom Pascal `sm_60` CUDA and Haswell AVX2 kernel sources |
| `profiles/expert-profile-qwen4-40x256.bin` | Pre-trained 40×256 Qwen4 expert routing profile (82 KB) |
| `run/qwen4-35b-q4kxl.json`, `run/qwen4-35b-q6kxl.json`, `run/qwen4-35b-q8_0.json` | Tuned 256K-context config templates (`--vram-reserve-mib 448` + DFlash2 for Q4/Q6; Dec 7 Unsloth MTP `rt-iq4nl`, `STRATA_ATTN_SM60_HFMA2=1`, `STRATA_SELECT_LONG_AT=0`, `STRATA_Q8_INPLACE=1`, `STRATA_GR_Q8_SM60=12`, `--vram-reserve-mib 256` for Q8_0) |
| `bin/strata-launch-qwen4`, `bin/strata-drop-cache` | Portable `llama-swap` launcher (waits for VRAM/RAM release) and rootless page-cache dropper |
| `llama-swap/qwen4-entry.yaml` | Drop-in `llama-swap` entries for `qwen4` (`UD-Q4_K_XL`), `qwen4-q6` (`UD-Q6_K_XL`), and `qwen4-q8` (`Q8_0`) |
| `opencode/qwen4-opencode-snippet.json` | Drop-in OpenCode entries for `qwen4`, `qwen4-q6`, and `qwen4-q8` (256K context, text+image, `off`/`low`/`high`/`xhigh`) |
| `tools/bench_qwen4.py`, `tools/collect_profile.py` | Portable 6-case 256K benchmark harness (supports DFlash2 overrides) & expert-profile collector |
| `BASE-COMMIT.txt`, `CHANGED-FILES.txt`, `build-flags.txt` | Exact upstream base commit, file inventory, and CMake/Ninja build flags |
| `REPORT.md` | Full kernel design, Q6-vs-Q4 progression tables, unit parity results, and live serving verification |

---

## Optional: Verify Kernel Parity & Benchmark on Your Machine

If you built with `--with-tests` (or `-DSTRATA_BUILD_TESTS=ON`):

```bash
cd /path/to/Strata-qwen4
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="/path/to/cuda-12.9/lib64:$LD_LIBRARY_PATH"

# 1) DFlash2 Q4_0 parity, full forward parity (XMAD + GP100 HFMA2), and ring rebuild parity
./build-q4lite-sm60/dflash2_q4_parity
./build-q4lite-sm60/dflash2_parity
STRATA_DF2_HFMA2=1 ./build-q4lite-sm60/dflash2_parity
./build-q4lite-sm60/dflash2_ring_test

# 2) All Qwen4 UD-Q4_K_XL, UD-Q6_K_XL, & Q8_0 GPU + AVX2 CPU expert pairs (2048x512): 0 failures
for pair in q8_0/q8_0 q6_K/q6_K q4_K/q6_K q4_K/q5_K q5_K/q5_K q5_K/q6_K iq4_nl/iq4_nl; do
  Q4KQ_PARITY_EMBD=2048 Q4KQ_PARITY_FF=512 STRATA_KQ_EXPERT_SM60=1 STRATA_KQ256=1 \
    ./build-q4lite-sm60/native_expert_parity --synthetic --bench "$pair"
done
./build-q4lite-sm60/kq_dots_avx2_test
STRATA_KQ256=1 ./build-q4lite-sm60/kq_cpu_bench --pairs q8_0/q8_0 --threads 1,13 --nt 1,2,4,6,8 --mb 512 --reps 2

# 3) Dense XMAD MMVQ & G=8 qsa_pattn fix: 0 failures
STRATA_KQ_DENSE_SM60=1 ./build-q4lite-sm60/native_dense_parity
STRATA_KQ_DENSE_SM60=1 ./build-q4lite-sm60/native_dense_types_parity
STRATA_PATTN_SM60=1 ./build-q4lite-sm60/qsa_pattn_parity

# 4) Attention & KV streaming parity + micro-bench (0 failures)
STRATA_ATTN_SM60_HFMA2=1 ./build-q4lite-sm60/kv_stream_parity
STRATA_ATTN_SM60_HFMA2=1 ./build-q4lite-sm60/kv_window_parity
STRATA_ATTN_SM60_HFMA2=1 ./build-q4lite-sm60/batch_rows_parity
STRATA_ATTN_SM60_HFMA2=1 ./build-q4lite-sm60/qsa_rows_bench

# 5) 6-case 256K floor/median/avg benchmark
python3 tools/bench_qwen4.py /path/to/qwen4-35b-q6kxl.json p100-q6-df2
```
