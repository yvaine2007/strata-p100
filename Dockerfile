# syntax=docker/dockerfile:1
#
# P100 Strata Special Kernels - all-in-one Docker image.
#
# Builds all five vendored Strata engines for Tesla P100 (sm_60) on CUDA 12.9
# (CUDA 13 dropped Pascal support), plus a shared Python venv, the CPU vision
# encoder and llama-swap, which hot-swaps one model at a time behind port 8080.
#
# Layout inside the image:
#   /opt/strata/src/engine/<name>/   engine sources + build-*/ output dirs
#   /opt/strata/.venv/               shared Python venv (Strata Terminal deps)
#   /opt/strata/config/<bundle>/run/ run JSONs (host paths, rewritten at launch)
#   /opt/strata/docker/              entrypoint, launcher, path rules, config
#   /opt/strata/bin/llama-swap       llama-swap binary
#
# Model weights are NOT in the image: mount your data at /mnt/models/strata-data.
#
# Build:    docker build -t strata-p100 .
# Run:      docker run --gpus all -p 8080:8080 -v <data>:/mnt/models/strata-data \
#             -e STRATA_KEY=*** strata-p100
# See docker/README-Docker.md for details.

ARG CUDA_VERSION=12.9.1
# No --platform on the FROM lines on purpose: the CI workflow's buildx already
# pins linux/amd64, and plain `docker build` uses the host platform, which is
# what Tesla P100 hosts (x86_64) need. Setting --platform=$TARGETPLATFORM in
# FROM only earns a "redundant" lint warning.

########## 1. builder ##########
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04 AS builder

ARG LLAMA_SWAP_VERSION=286
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential \
      binutils \
      cmake \
      ninja-build \
      git \
      curl \
      ca-certificates \
      python3 \
      python3-venv \
      python3-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/strata

# --- engine sources first: they change rarely, so most pushes hit the cache ---
COPY engine/ src/engine/

# --- shared Python venv (union of the three Strata Terminal requirement sets;
#     qwen38-0.2.11's serve/ speaks the same dependency dialect) ---
RUN python3 -m venv .venv \
 && .venv/bin/pip install --no-cache-dir -U pip \
 && .venv/bin/pip install --no-cache-dir \
      -r src/engine/nemochonk/terminal/requirements.txt \
      -r src/engine/qwen4/terminal/requirements.txt \
      -r src/engine/qwen4-nariq/terminal/requirements.txt

# --- nemochonk (RubenTorney Strata fork): documented flags only ---
RUN cmake -S src/engine/nemochonk/engine/src/nemochonk \
      -B src/engine/nemochonk/build-nemochonk-sm60 -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=60 \
 && cmake --build src/engine/nemochonk/build-nemochonk-sm60 \
      --target strata-nemochonk -j "$(nproc)"

# --- nemochonk ncx (vendored Strata v0.2.42 tree, engine/nemochonk-0.2.42):
#     the .strata v3.1 pack runtime with the cleanroom IQ2/IQ3 codecs and the
#     P100-measured arch config (ncx_arch.hpp PASCAL_SM60: FP32 cuBLAS prefill
#     + float expert path, all dp4a off). Standalone build: passing
#     CMAKE_CUDA_ARCHITECTURES=60 marks the arch user-set, which skips the auto
#     multi-SM list (it starts at sm_75) - same trick as the fork step above.
#     Only the `ncx` target: nemochonk_core, ncx_zstd and ncx_cpuexp (the AVX2
#     IQ dequant fallback behind the CPU-expert path) link in as dependencies.
#     (Upstream's engine-internal version string is 0.1.94; the tree is from
#     the v0.2.42 tag.) ---
RUN cmake -S src/engine/nemochonk-0.2.42/src/nemochonk \
      -B src/engine/nemochonk-0.2.42/build-ncx-sm60 -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=60 \
 && cmake --build src/engine/nemochonk-0.2.42/build-ncx-sm60 \
      --target ncx -j "$(nproc)"

# --- nemochonk-gyro1 (agentionai/Strata v0.2.40-gyro1 fork tree, engine/nemochonk-gyro1):
#     the ONLY runtime for the trellis-quantized Gyro GGUF packs (TQ2_T / TQK6 / TQK7 /
#     TQP5..7 codecs, decoded in ncx_iq_codec.cuh). Same ncx target and the same sm_60
#     trick as the 0.2.42 step above: CMAKE_CUDA_ARCHITECTURES=60 marks the arch user-set,
#     which skips the auto multi-SM list; ncx_arch.hpp then picks the PASCAL_SM60 path
#     (no DP4A on sm_60 -> FP32 cuBLAS prefill + float expert path). Field-verified on the
#     P100 box 2026-12-28: the 21.6 GiB Gyro-S pack loads in ~75 s and decodes at ~12
#     tok/s (CPU experts auto-enable over the 2.6 GB/s host link). Engine-internal version
#     string is 0.1.92 (fork CMakeLists project(strata VERSION 0.1.92)). ---
RUN cmake -S src/engine/nemochonk-gyro1/src/nemochonk \
      -B src/engine/nemochonk-gyro1/build-ncx-sm60 -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=60 \
 && cmake --build src/engine/nemochonk-gyro1/build-ncx-sm60 \
      --target ncx -j "$(nproc)"

# --- qwen4 (Strata q4-lite): flags per "qwen4 35b a3b patches/build-flags.txt",
#     the exact CMakeCache of the machine that produced the benchmarks.
#     STRATA_ENABLE_CUDA is the switch that defines the `strata` server target
#     at all (cmake/strata_gpu_engine.cmake); without it the build is CPU-only
#     and ninja has no `strata` target. STRATA_PORTABLE=ON keeps the binary on
#     the AVX2 baseline so it also runs on CPUs without the AVX-512/VNNI that
#     the CI builder has. ---
RUN cmake -S src/engine/qwen4/engine \
      -B src/engine/qwen4/build-q4lite-sm60 -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=60 \
      -DSTRATA_ENABLE_CUDA=ON \
      -DSTRATA_EXPERIMENTAL_SM60=ON \
      -DSTRATA_PORTABLE=ON \
      -DSTRATA_GEOMETRY=q4_lite \
      -DSTRATA_NATIVE_EXPERTS=ON \
      -DSTRATA_Q6K_EXPERTS=ON \
      -DSTRATA_BUILD_TESTS=OFF \
 && cmake --build src/engine/qwen4/build-q4lite-sm60 --target strata -j "$(nproc)"

# --- qwen38-0.2.11: the published snapshot ships without tests/ and bench/
#     (its CMakeLists admits this at L161), but a few test/bench targets are
#     gated only by STRATA_ENABLE_CUDA / STRATA_NATIVE_EXPERTS / UNIX rather
#     than by STRATA_BUILD_TESTS or an EXISTS check, so the generate step
#     aborts with "No SOURCES given to target: hc_q8_stream_test". Stub every
#     test/bench source the CMakeLists references with an empty file: the
#     image builds only --target strata, so the stubs are never compiled.
#     (tests/CMakeLists.txt and bench/micro are deliberately NOT created:
#     their absence keeps the EXISTS guards at L163/L2952 false.) ---
RUN cd src/engine/qwen38-0.2.11 && \
    grep -ohE '(tests|bench)/[A-Za-z0-9_/.-]+\.(cpp|cu|c|h|hpp)' CMakeLists.txt | sort -u | \
    while read -r f; do mkdir -p "$(dirname "$f")"; : > "$f"; done && \
    test -f tests/cuda/hc_q8_stream_test.cu

# --- qwen38-0.2.11 (Strata 0.2.11, smart-iq3s family): same CUDA switch as
#     above (its monolithic CMakeLists gates `add_executable(strata ...)` on
#     STRATA_ENABLE_CUDA too). STRATA_GGML_DIR points at the vendored
#     llama.cpp; the default (empty) would fetch a pinned commit from the
#     network at configure time, and the benchmark machine used this same
#     vendored tree. ---
RUN cmake -S src/engine/qwen38-0.2.11 \
      -B src/engine/qwen38-0.2.11/build-sm60 -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=60 \
      -DSTRATA_ENABLE_CUDA=ON \
      -DSTRATA_EXPERIMENTAL_SM60=ON \
      -DSTRATA_PORTABLE=ON \
      -DSTRATA_GGML_DIR=/opt/strata/src/engine/qwen38-0.2.11/third_party/llama.cpp \
      -DSTRATA_BUILD_TESTS=OFF \
 && cmake --build src/engine/qwen38-0.2.11/build-sm60 --target strata -j "$(nproc)"

# --- qwen4-nariq (Qwen4-35B-A3B NariQ bundle engine): flags per
#     "qwen4-35b-a3b-nariq/build-flags.txt" + STRATA_PORTABLE=ON (AVX2 floor,
#     see the qwen4 step above) ---
RUN cmake -S src/engine/qwen4-nariq/engine \
      -B src/engine/qwen4-nariq/build-nariq-sm60 -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=60 \
      -DSTRATA_ENABLE_CUDA=ON \
      -DSTRATA_EXPERIMENTAL_SM60=ON \
      -DSTRATA_PORTABLE=ON \
      -DSTRATA_GEOMETRY=q4_lite \
      -DSTRATA_NATIVE_EXPERTS=ON \
      -DSTRATA_OWN_CPU_QUANT=ON \
      -DSTRATA_Q6K_EXPERTS=ON \
      -DSTRATA_BUILD_TESTS=OFF \
 && cmake --build src/engine/qwen4-nariq/build-nariq-sm60 --target strata -j "$(nproc)"

# --- CPU vision encoder (strata-vision; shared by the qwen4 + nariq run configs) ---
RUN cmake -S src/engine/qwen4/terminal/tools/vision \
      -B src/engine/qwen4/build-vision -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
 && cmake --build src/engine/qwen4/build-vision --target strata-vision -j "$(nproc)"

# --- nemochonk CPU vision encoder (Pixtral mmproj support; the nemochonk tree
#     vendors the same tool, built separately so nemochonk entries can do vision) ---
RUN cmake -S src/engine/nemochonk/terminal/tools/vision \
      -B src/engine/nemochonk/build-vision -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
 && cmake --build src/engine/nemochonk/build-vision --target strata-vision -j "$(nproc)"

# --- llama-swap (release tarball keeps the binary at the archive root) ---
RUN curl -fsSL -o /tmp/llama-swap.tar.gz \
      "https://github.com/mostlygeek/llama-swap/releases/download/v${LLAMA_SWAP_VERSION}/llama-swap_${LLAMA_SWAP_VERSION}_linux_amd64.tar.gz" \
 && mkdir -p bin \
 && tar -xzf /tmp/llama-swap.tar.gz -C bin llama-swap \
 && rm /tmp/llama-swap.tar.gz \
 && test -x bin/llama-swap

# --- runtime config: run JSONs + docker/ helpers ---
# The "qwen4 35b a3b patches" source dir contains spaces, and BuildKit splits
# COPY sources on whitespace (quoted strings are not joined), so match its
# three spaces with exact single-char wildcards instead.
COPY qwen4-35b-a3b-nariq/run/              config/qwen4-35b-a3b-nariq/run/
COPY qwen4?35b?a3b?patches/run/            config/qwen4-35b-a3b/run/
COPY qwen4-q6k-and-qwen38-nvfp4/run/       config/qwen4-q6k/run/
COPY smart-iq3s/run/                       config/smart-iq3s/run/
COPY looped-qwen38-iq3s/run/               config/looped-qwen38-iq3s/run/
COPY nemochonk-95b-ud-q4-k-xl/run/         config/nemochonk-95b-ud-q4-k-xl/run/
COPY nemochonk-95b-ud-q8-k-xl/run/         config/nemochonk-95b-ud-q8-k-xl/run/
COPY docker/                               docker/

# --- slim: drop build intermediates, strip binaries ---
RUN find src/engine -type d -name CMakeFiles -prune -exec rm -rf {} + 2>/dev/null || true; \
    find src/engine -type f \( -name '*.o' -o -name '*.obj' \) -delete 2>/dev/null || true; \
    find src/engine -type f \( -name 'strata*' -o -name 'ncx' -o -name '*.so' -o -name '*.so.*' \) \
      -exec strip --strip-unneeded {} + 2>/dev/null || true; \
    find /opt/strata -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true; \
    true

########## 2. runtime ##########
FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu24.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 \
      ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Same absolute paths as in the builder: venv shebangs, RPATHs and run configs
# all keep working without patching.
COPY --from=builder /opt/strata /opt/strata

RUN mkdir -p /var/log/strata /run/strata /mnt/models/strata-data \
 && chmod +x /opt/strata/docker/*.sh /opt/strata/bin/llama-swap \
 && find /opt/strata/docker -name '*.sed' -exec chmod 0644 {} +

ENV STRATA_HOME=/opt/strata \
    PATH=/opt/strata/bin:$PATH

VOLUME ["/mnt/models/strata-data"]
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=5)" || exit 1

ENTRYPOINT ["/bin/sh", "/opt/strata/docker/entrypoint.sh"]
