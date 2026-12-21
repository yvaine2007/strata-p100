# Looped-Qwen3.8-Flash-Next (`T=2`) IQ3_S on Tesla P100 (`sm_60`)

Custom Tesla P100 (`sm_60`) CUDA kernels, Strata 0.2.11 patches, and tuned runtime configuration for running **[alesha-pro/Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next)** (the 268 MB drop-in recurrent-depth adapter for frozen `Qwen3.8-Flash-Next`) on a single 16 GB Tesla P100 with CPU RAM MoE offload, DFlash 2 speculative decoding, int8 KV streaming, and 256K context.

All loop-adapter paths are **100% opt-in behind `--loop-adapter`**. When omitted, the same `strata` binary behaves identically to stock `smart-iq3s` (e.g. Swift 1.5 IQ3_S_G8 or UD-Q5_K_XL).

### Headline Results on 1× Tesla P100 (16 GB) + Xeon E5-2697 v3 (125 GiB RAM)

| Setup | Floor (tok/s) | Median (tok/s) | Avg (tok/s) | Prefill 10K / 18K (tok/s) | Adapter VRAM | VRAM Expert Cache |
|---|---:|---:|---:|---:|---:|---:|
| Stock FP32 looped (`STRATA_LOOP_SM60=0`) | `30.9` | `36.2` | `38.3` | `400.8 / 402.8` | `271.6 MiB` | `4,425 slots` |
| **P100 `sm_60` FP16 + tuned cache (deployed)** | **`33.2` (+7.4%)** | **`40.8` (+12.7%)** | **`41.6` (+8.6%)** | **`409.8 / 413.6`** | **`148.4 MiB`** | **`4,607 slots` (+182)** |

- **Numerical parity vs FP32 reference (`tools/quant_quality.py`):**
  - Prefill (20 prompts, full-vocab): **100.00% top-1**, mean KL **`0.00267`**, median KL **`0.00005`** (indistinguishable from FP32 `sm_60` KL `0.00271`).
  - Decode (4,995 positions across code/docs/english/multilingual/agent): **97.08% top-1**, mean KL **`0.00717`**, PPL **`4.071`** (vs FP32 reference `4.080`).
- **CrossPassMixer microbenchmark (7-token decode window, ×16 layers):** `5.55 ms` → **`0.49 ms`** (**11.2× speedup**, `rel_rms = 6.7e-8`).

---

## Step-by-Step Guide: How to Add This to Your P100 Strata Setup

### Prerequisites

1. **Base model:** A compatible frozen `Qwen3.8-Flash-Next` GGUF + Strata pack (tested with ISTA-DASLab's `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S` — note: do **not** stack the looped adapter on fine-tuned weights like Swift 1.5; it was trained against the frozen base `Qwen3.8-Flash-Next`).
2. **Supporting files:**
   - DFlash 2 drafter pack (`qwen3.8-flash-next-dflash2.q4_0-selq4.pack`) + MTP `draft_vocab_en.bin`
   - Expert profile (`expert-profile.bin`)
   - Optional vision projector (`mmproj-Qwen3.8-Flash-Next-BF16.gguf`)
3. **Build tools:** CUDA 12.x (`nvcc` targeting `sm_60`), GCC 13+, CMake, Ninja, Python 3.10+.
4. **Source tree:** Pristine [Strata 0.2.11](https://github.com/Niko1221/Strata) (or an existing `Strata-0.2.11` tree already patched with `../smart-iq3s/strata-0.2.11-p100.patch`).

---

### Step 1: Download the Looped Adapter Weights (~268 MB)

Download `ckpt_final.safetensors` and `ckpt_final.json` from Hugging Face:

```bash
mkdir -p /mnt/models/strata-data/looped-qwen38
hf download alesha-pro/Looped-Qwen3.8-Flash-Next \
  ckpt_final.safetensors ckpt_final.json \
  --local-dir /mnt/models/strata-data/looped-qwen38
```

Verify SHA-256 checksums:

```bash
sha256sum /mnt/models/strata-data/looped-qwen38/ckpt_final.{safetensors,json}
# Expected:
# 021b46c882468bd623b81a887ebd3ed2dcbc4c3a00a53e1ebb3b7c1d21230602  ckpt_final.safetensors
# 18abd13b055cfa771783d9141380b9f27cd800b1da2613f620a1fd86eacaf8b7  ckpt_final.json
```

> Keep `ckpt_final.json` in the same directory as `ckpt_final.safetensors`; Strata automatically reads the nested `"loop_config"` metadata (`core_start=16`, `core_end=32`, `coda_lora_layers=8`, `lora_alpha=32.0`, `t_max=null`).

---

### Step 2: Patch Strata 0.2.11 (or Skip Using Vendored Engine)

> **Recommended:** A pre-patched, self-contained Strata `0.2.11` tree (with all P100 `sm_60` and loop-adapter changes already applied) is vendored under [`../engine/qwen38-0.2.11/`](../engine/qwen38-0.2.11/). You can skip patching and build directly:
> ```bash
> cmake -S engine/qwen38-0.2.11 -B build-sm60 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=60 -DSTRATA_EXPERIMENTAL_SM60=ON
> cmake --build build-sm60 -j $(nproc)
> ```

Choose **one** of the two patch paths depending on your starting tree:

#### Option A — Starting from a pristine Strata 0.2.11 release

```bash
cd /path/to/Strata-0.2.11
patch -p1 < /path/to/P100-Strata-Special-Kernels/looped-qwen38-iq3s/strata-0.2.11-p100-looped-full.patch
```

#### Option B — Starting from a Strata 0.2.11 tree already patched with `smart-iq3s/strata-0.2.11-p100.patch`

```bash
cd /path/to/Strata-0.2.11
patch -p1 < /path/to/P100-Strata-Special-Kernels/looped-qwen38-iq3s/looped-adapter-sm60.patch
```

Both options produce the exact same patched source tree (including the `sm_60` XMAD `dp4a`, `STRATA_SELECT_SIMT=3` HFMA2 scorer, `STRATA_IQ3XXS_XMAD=1`, and all custom `sm_60` loop-adapter kernels). See `CHANGED-FILES.txt` for the full file list, or browse the new kernel files directly under `src/`.

---

### Step 3: Build Strata for Tesla P100 (`sm_60`)

Configure and build with Ninja using the flags in `build-flags.txt`:

```bash
cd /path/to/Strata-0.2.11
export PATH="/path/to/cuda-12.9/bin:$PATH"

cmake -S . -B build-sm60 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=60 \
  -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_ENABLE_LLAMA=ON \
  -DSTRATA_ENABLE_TESTS=OFF

ninja -C build-sm60 strata
```

---

### Step 4: Configure & Run

#### Option 1 — Standalone Strata server

Copy `run/ista-iq3s-looped.json` and update the file paths (`exe`, `--pack`, `--native`, `--ple-gguf`, `--expert-profile`, `--mtp`, `--draft-model`, `--loop-adapter`, `tokenizer`, `vision`, `log`) for your machine.

The key looped additions over a stock P100 `smart-iq3s` config are:

- **CLI flags (in both `args` and `user_args`):**
  ```json
  "--vram-reserve-mib", "448",
  "--loop-adapter", "/mnt/models/strata-data/looped-qwen38/ckpt_final.safetensors",
  "--loop-passes", "2"
  ```
- **Environment variables (in `env`):**
  ```json
  "STRATA_LOOP_SM60": "1",
  "STRATA_LOOP_FP16": "1",
  "STRATA_LOOP_PROFILE_WEIGHT": "1.8"
  ```

Launch directly:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID \
STRATA_ADAPT_OVERLAP=1 STRATA_ADAPT_OVERLAP_RESIDENT=1 STRATA_EXCHANGE_ROTATE=1 \
STRATA_DENSE_F32=1 STRATA_PATTN_SM60=1 \
STRATA_LOOP_SM60=1 STRATA_LOOP_FP16=1 STRATA_LOOP_PROFILE_WEIGHT=1.8 \
/path/to/Strata-0.2.11/.venv/bin/python /path/to/Strata-0.2.11/serve/server.py \
  --engine strata --config /path/to/ista-iq3s-looped.json --port 8080
```

> **Multi-GPU / display-GPU note:** Always set `CUDA_DEVICE_ORDER=PCI_BUS_ID` when a secondary display GPU (e.g., GTX 750 Ti) is present so device `0` maps reliably to the Tesla P100.

#### Option 2 — Under `llama-swap`

Add the `smart-ista` block from `llama-swap/smart-ista-entry.yaml` to your `llama-swap` `config.yaml` (updating paths to your launcher and JSON config) and restart `llama-swap`. Look for these lines in your engine log on startup to confirm every optimization is active:

```text
strata generate: loop adapter loaded (T=2 core=[16,32) coda=8 hooks=210 bridges=0 sm60=1 fp16=1 vram=148.4 MiB mode=gated_workspace cd_omega=0.000)
strata generate: STRATA_LOOP_PROFILE_WEIGHT=1.80 applied to core layers [16,32)
strata generate: expert cache 4607 slots, 8.86 GiB of VRAM
strata serve: prompt chunk auto: 14080 tokens, a 384-slot ring
```

---

### Step 5: Optional Verification & Microbenchmarks

1. **Kernel parity & speedup microbenchmark (`tools/loop_adapter_sm60_check.cu`):**
   ```bash
   nvcc -O3 -arch=sm_60 -I/path/to/Strata-0.2.11 \
     tools/loop_adapter_sm60_check.cu -lcublas -o /tmp/loop_adapter_sm60_check
   LD_LIBRARY_PATH=/path/to/cuda-12.9/lib64 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
     /tmp/loop_adapter_sm60_check
   ```
2. **Teacher-forced KL & PPL parity check (`Strata-0.2.11/tools/quant_quality.py`):**
   ```bash
   python3 tools/quant_quality.py prompt --config ista-iq3s-looped.json --out /tmp/pf_ref \
     --gpu-experts --env STRATA_LOOP_SM60=0 --env STRATA_LOOP_FP16=0
   python3 tools/quant_quality.py prompt --config ista-iq3s-looped.json --out /tmp/pf_f16 \
     --gpu-experts --env STRATA_LOOP_SM60=1 --env STRATA_LOOP_FP16=1
   python3 tools/quant_quality.py pcompare /tmp/pf_ref /tmp/pf_f16
   ```
3. **6-case floor & greedy benchmark (`tools/loop_bench.py` + `tools/compare_runs.py`):**
   ```bash
   STRATA_BASE_CFG=./run/ista-iq3s-looped.json \
     python3 tools/loop_bench.py both tuned ENV:STRATA_LOOP_SM60=1 ENV:STRATA_LOOP_FP16=1 ENV:STRATA_LOOP_PROFILE_WEIGHT=1.8
   python3 tools/compare_runs.py tuned
   ```

---

## Flags & Environment Variables Reference

| Knob | Recommended | Default | Purpose |
|---|---:|---:|---|
| `--loop-adapter PATH` | `ckpt_final.safetensors` | off | Enables recurrent-depth loop adapter (omitting keeps 100% stock behavior) |
| `--loop-passes N` | `2` | `2` | Number of passes over core `[16, 32)` (`2` = 64 effective layers; supports `2..8`) |
| `--loop-cd-omega F` | `0.0` | `0.0` | Optional ratio-preserving LoopCD-Hidden contrastive depth boost |
| `--vram-reserve-mib N` | `448` | `768` | Lowered safely from `768` (`~378 MiB` still free after all 7 window graphs) for `+127` more VRAM expert slots |
| `STRATA_LOOP_SM60` | `1` | `1` | Coalesced `B_t`, multi-token RPB/split-K/warp-split kernels, cached unit `m_prev`, fused multi-target LoRAs (`0` = stock reference) |
| `STRATA_LOOP_FP16` | `1` | `0` | Prescaled FP16 (`×64`) 2D adapter weights + FP32 1D gates/accumulation + `cublasGemmEx(16F,16F->32F)` prefill (`-123 MiB` VRAM) |
| `STRATA_LOOP_PROFILE_WEIGHT` | `1.8` | `1.0` | Boosts core layers `[16, 32)` when loading `--expert-profile` so VRAM cache reflects their 2× execution rate |
| `STRATA_LOOP_DFLASH_BRIDGE` | `0` | `0` | Experimental `ResidualTapBridge` loader (measured `-4.6 tok/s` regression on DFlash2 acceptance; leave `0`) |
| `STRATA_LOOP_COMMIT_BATCH` | `0` | `0` | Experimental 2-launch batched commit (`71.56` vs `70.89 ms/win`; leave `0`) |

---

## Files in This Folder

- `README.md` — this setup and usage guide
- `REPORT.md` — P100 kernel design notes, microbenchmarks, KL/PPL parity tables, and ablation log
- `strata-0.2.11-p100-looped-full.patch` — complete `-p1` patch against pristine Strata 0.2.11
- `looped-adapter-sm60.patch` — incremental `-p1` patch on top of `../smart-iq3s/strata-0.2.11-p100.patch`
- `CHANGED-FILES.txt` — list of added and modified engine files
- `build-flags.txt` — CMake build flags for `sm_60`
- `src/` — standalone copies of `loop_adapter.hpp`, `loop_adapter.cu`, and `loop_adapter_sm60.cuh`
- `run/ista-iq3s-looped.json` — full served run config
- `llama-swap/smart-ista-entry.yaml` — `llama-swap` model entry
- `tools/` — `loop_adapter_sm60_check.cu`, `loop_bench.py`, and `compare_runs.py`
