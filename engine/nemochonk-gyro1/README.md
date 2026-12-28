# nemochonk-gyro1 — vendored agentionai/Strata v0.2.40-gyro1 (ncx runtime)

This directory is a **vendored, pruned copy** of the
[agentionai/Strata](https://github.com/agentionai/Strata) **v0.2.40-gyro1**
fork (source tarball `Strata-0.2.40-gyro1.tar.gz`), kept here so CI can build
the `ncx` binary that runs the **trellis-quantized Gyro GGUF** packs. It is a
sibling of [`nemochonk-0.2.42/`](../nemochonk-0.2.42/) (same layout, same
`ncx` target) but a different upstream tree.

## Why it exists

The Gyro-S / Gyro-M GGUF packs use **trellis quantization**
(`TQ2_T` / `TQK6` / `TQK7` / `TQP5..7` codecs, decoded in
`src/nemochonk/ncx/ncx_iq_codec.cuh`). The `nemochonk-0.2.42` tree does **not**
carry these codecs — this fork does. It is the **only** runtime for those
packs. Everything else about the `ncx` build matches the 0.2.42 step (see the
repo `Dockerfile`): same `ncx` target, same `CMAKE_CUDA_ARCHITECTURES=60` sm_60
trick (passing the arch marks it user-set and skips the auto multi-SM list),
and `ncx_arch.hpp` then picks the `PASCAL_SM60` path — sm_60 has no DP4A, so
FP32 cuBLAS prefill + a float expert path.

## License

MIT — see [LICENSE](LICENSE) (Copyright (c) 2026 Niko1221 and the Strata
contributors). Third-party notices (alesha-pro, etc.) are in
[src/nemochonk/NOTICE.md](src/nemochonk/NOTICE.md). Bundled third-party code
keeps its own licenses under `third_party/stb/`, `third_party/zstd-dec/`, and
`third_party/ggml/`.

## Layout (mirrors nemochonk-0.2.42)

| Path | What |
| --- | --- |
| `CMakeLists.txt` | fork engine root; `project(strata VERSION 0.1.92)` → the binary reports `0.1.92` |
| `include/strata/` | public headers (567 files) |
| `src/nemochonk/` | engine sources: top-level (24) + `ncx/` (68) + `pack/` (36) + `hip/` (4) + `sycl/` (22) |
| `src/quant/`, `src/spec/` | quantization codecs + suffix drafter (linked by `nemochonk_core`) |
| `src/image/vae/safetensors_lite.hpp` | safetensors reader, kept at its `vae/` path (`nc_safetensors.hpp` includes `../image/vae/safetensors_lite.hpp`) |
| `src/kernels/cuda/tq_lut_i8.cuh` | trellis decode LUT — the one file pulled from the fork's `src/kernels/` |
| `third_party/{stb,zstd-dec,ggml}/` | image decode, zstd decompress, trellis tables (`ggml-common-tq.h`) |

## What was NOT vendored

The fork's `engine/` tree is much larger than the `ncx` target needs. Pruned to
the compile closure:

- **Top level**: `bench/`, `cmake/`, `metal/`, `spark/`, `sycl/`, `tests/`, and
  `CMakePresets.json` are not vendored (`include/`, `src/`, `third_party/`, and
  `CMakeLists.txt` are).
- **`src/` siblings**: kept only `nemochonk/`, `quant/`, `spec/`, plus
  `image/vae/safetensors_lite.hpp` (1 of 31 files) and
  `kernels/cuda/tq_lut_i8.cuh` (1 of 249). Dropped: `artifact/`, `backends/`,
  `bridge/`, `comm/`, `core/`, `dsv41/`, `glimmer/`, `hy4flash/`,
  `hy4flash_gguf/`, `inkling2/`, `ling32/`, `mgpu/`, `ngram/`, `plan/`,
  `platform/`, `prefill/`, `program/`, `q4lite/`, `qwen35/`, `split/`, `tp/`.
- **`third_party/`**: kept `stb/`, `zstd-dec/`, `ggml/`. Dropped `gufo/`,
  `libstrix/`, `sfnx/`, `strata-ggml/`, `strata-gguf-py/`.

## Verification (done before vendoring)

- Every `${_engine_root}` source reference in `src/nemochonk/CMakeLists.txt`
  resolves inside this tree.
- **Include-closure BFS** from the actual `ncx` build's source list
  (`nemochonk_core` + `ncx_zstd` + `ncx` + `ncx_cpuexp`; 134 files): every
  tree-internal `#include` resolves. The only unresolved ones are C/C++
  standard, CUDA/HIP, and OS headers (all platform-guarded or standard), plus
  the `ZSTD_LEGACY_SUPPORT`-gated `../legacy/zstd_legacy.h` (defaults to `0`,
  never compiled). `strata/core/geometry_selected.hpp` is a `__has_include`-
  guarded generated header — absent here, so `geometry.hpp` falls back to the
  in-tree default (`flash_next`), exactly as the 0.2.42 build does.
- The two trellis files this fork needs and 0.2.42 lacks —
  `third_party/ggml/ggml-common-tq.h` and `src/kernels/cuda/tq_lut_i8.cuh` —
  are vendored and confirmed inside the closure.

## Build

CI builds it (repo `Dockerfile`, the `nemochonk-gyro1` step):

```sh
cmake -S src/engine/nemochonk-gyro1/src/nemochonk \
      -B src/engine/nemochonk-gyro1/build-ncx-sm60 -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=60 \
 && cmake --build src/engine/nemochonk-gyro1/build-ncx-sm60 --target ncx
```

Field-verified on a Tesla P100 (sm_60) + 32 GB host on 2026-12-28: the
21.6 GiB `NemoChonk-Nano-95B-A7B-Gyro-S.gguf` loads in ~75 s and decodes at
~12 tok/s (CPU experts auto-enable over the host link). See the repo README
「我的实测」 for the full numbers.