# Self-Contained P100 (`sm_60`) Engine Source Trees

Complete, pre-patched source snapshots from the machine that produced these benchmarks, included here so every NemoChonk and Qwen setup stays buildable even if upstream commits, branches, or repositories change or disappear.

- **Included:** `nemochonk/`, `qwen4/`, `qwen4-nariq/`, and `qwen38-0.2.11/` (with P100 `sm_60` kernels, `terminal/` or `serve/` Python servers, and `tools/`).
- **Not included here:** `inkling2/` (dropped from the vendored `engine/` snapshots; the existing `inkling2/` folder at the repo root is left untouched).
- **Excluded to keep the repo clean:** `.git/`, build directories (`build-*`), `.venv/`, `__pycache__/`, `*.bak*`, `*.log`, compiled objects/libraries, docs media, and `llama.cpp` vocab/doc/build artifacts.

## Subfolders

| Subfolder | Serves | Source Snapshot |
| --- | --- | --- |
| `nemochonk/` | `nemochonk-95b-ud-q4-k-xl/`, `nemochonk-95b-ud-q8-k-xl/` | `RubenTorney/Strata` `feat/nemochonk-nano-95b` (`159bb75`, plus live P100 `sm_60` changes) |
| `qwen4/` | `qwen4 35b a3b patches/`, `qwen4-q6k-and-qwen38-nvfp4/` | `Niko1221/Strata` `qwen4-p100` (`c84775f`, plus live P100 `sm_60` changes) |
| `qwen4-nariq/` | `qwen4-35b-a3b-nariq/` | `Niko1221/Strata` `qwen4-p100` (`c84775f` + the full NariQ P100 patch set, incl. the all-VRAM `Q3_NL_256` MoE engine and v12 prefill/VRAM work) |
| `qwen38-0.2.11/` | `smart-iq3s/`, `looped-qwen38-iq3s/`, `qwen38-strata-0.2.11-dec11/` | Strata `0.2.11` with live P100 `sm_60` and loop-adapter changes |

## Build Commands (Tesla P100, `sm_60`)

Replace `/path/to/cuda-12.9` with your CUDA toolkit path if `nvcc` is not on `PATH`.

### 1. NemoChonk (`engine/nemochonk/`)

```bash
cmake -S engine/nemochonk/engine/src/nemochonk -B build-nemochonk-sm60 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=60
cmake --build build-nemochonk-sm60 -j$(nproc)
```

Serve via `engine/nemochonk/terminal/serve/server.py` with `PYTHONPATH=engine/nemochonk/terminal`.

### 2. Qwen4 & Qwen3.8 NVFP4-GPTQ (`engine/qwen4/`)

**Single Tesla P100 (`sm_60`, primary target):**

```bash
cmake -S engine/qwen4/engine -B build-q4lite-sm60 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=60 \
  -DSTRATA_EXPERIMENTAL_SM60=ON
cmake --build build-q4lite-sm60 -j$(nproc)
```

**Multi-GPU (`2+ P100` or `P100 + V100`):**

- For **2+ P100s**, keep `-DCMAKE_CUDA_ARCHITECTURES=60`.
- For **1× P100 (`sm_60`) + 1× V100 (`sm_70`)**, build a fatbinary targeting both architectures:
  ```bash
  cmake -S engine/qwen4/engine -B build-q4lite-sm60-sm70 \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="60;70" \
    -DSTRATA_EXPERIMENTAL_SM60=ON
  cmake --build build-q4lite-sm60-sm70 -j$(nproc)
  ```
- Includes the multi-GPU `--layer-split` + `--draft dflash2` fixes (`df2_deferred` and `--draft auto` `df2.context_async` both route through `df2_win_taps()` instead of stage 0's `ver.tap_dev()`, while single-GPU keeps the direct zero-copy `ver.tap_dev()` path). See [issue #8](https://github.com/zzzprojectpage/P100-Strata-Special-Kernels/issues/8).
- Note: multi-GPU code paths are community-supported and cannot be hardware-tested on this single-P100 machine; please report any regression with the diagnostic pointers printed by `dflash2.cpp`.

Serve via `engine/qwen4/terminal/serve/server.py` with `PYTHONPATH=engine/qwen4/terminal`.

### 3. Qwen3.8 on Strata 0.2.11 (`engine/qwen38-0.2.11/`)

```bash
cmake -S engine/qwen38-0.2.11 -B build-sm60 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=60 \
  -DSTRATA_EXPERIMENTAL_SM60=ON
cmake --build build-sm60 -j$(nproc)
```

For **1× P100 + 1× V100**, pass `-DCMAKE_CUDA_ARCHITECTURES="60;70"`. Both `df2_deferred` and `--draft auto` `df2.context_async` are fixed to route through `df2_win_taps()` on `--layer-split`.

Serve via `engine/qwen38-0.2.11/serve/server.py`.

### 4. Qwen4-35B-A3B NariQ, all-VRAM experts (`engine/qwen4-nariq/`)

```bash
cmake -S engine/qwen4-nariq/engine -B build-nariq-sm60 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=60 \
  -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_GEOMETRY=q4_lite
cmake --build build-nariq-sm60 -j$(nproc) --target strata
```

Serve via `engine/qwen4-nariq/terminal/serve/server.py` with `PYTHONPATH=engine/qwen4-nariq/terminal` (see `../qwen4-35b-a3b-nariq/README.md` for the model files, derived-pack generation, and the tuned run config). Single P100 16GB only: all 40×256 routed experts must fit in VRAM (11.48 GiB), leaving ~146 MiB free — do not raise `--prefill` past 4096.

## Attribution

Original engine code is from [Niko1221/Strata](https://github.com/Niko1221/Strata) and [RubenTorney/Strata](https://github.com/RubenTorney/Strata) (plus vendored third-party libraries under their respective licenses). Each subfolder retains its upstream `LICENSE` file.
