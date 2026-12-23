#!/bin/sh
# launch-engine.sh <engine-key> <run-config.json> <port>
#
# Starts one Strata engine behind llama-swap:
#   1. waits until the previous model released VRAM (P100) and page-locked RAM,
#   2. evicts model files from the page cache (best effort),
#   3. rewrites host paths in the run JSON to container paths using
#      docker/path-rules/<engine-key>.sed (mount over that dir to customise),
#      and optionally applies STRATA_PLE_IO (direct|mmap|ram) over --ple-io ram,
#   4. execs the engine's terminal server.py with the shared venv.
#
# Engine keys: nemochonk | qwen4 | qwen38 | nariq
set -eu

engine="${1:-}"
cfg="${2:-}"
port="${3:-}"

case "$engine" in
  nemochonk) ROOT=/opt/strata/src/engine/nemochonk;     SERVE=terminal/serve/server.py ;;
  qwen4)     ROOT=/opt/strata/src/engine/qwen4;         SERVE=terminal/serve/server.py ;;
  qwen38)    ROOT=/opt/strata/src/engine/qwen38-0.2.11; SERVE=serve/server.py ;;
  nariq)     ROOT=/opt/strata/src/engine/qwen4-nariq;   SERVE=terminal/serve/server.py ;;
  *) echo "[launch] unknown engine key: '$engine' (nemochonk|qwen4|qwen38|nariq)" >&2; exit 2 ;;
esac

if [ ! -f "$cfg" ]; then
  echo "[launch] run config not found: $cfg" >&2
  exit 2
fi
if [ -z "$port" ]; then
  echo "[launch] usage: launch-engine.sh <engine-key> <run-config.json> <port>" >&2
  exit 2
fi

# ---- wait for the previous model to release the GPU (skip: STRATA_SKIP_GPU_WAIT=1) ----
if [ "${STRATA_SKIP_GPU_WAIT:-0}" != "1" ]; then
  if [ -n "${STRATA_GPU_ID:-}" ]; then GPUOPT="--id=${STRATA_GPU_ID}"; else GPUOPT=""; fi
  i=0
  while [ "$i" -lt "${STRATA_GPU_WAIT_MAX_S:-90}" ]; do
    used=$(nvidia-smi $GPUOPT --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n 1)
    if [ -n "$used" ] && [ "$used" -lt "${STRATA_GPU_FREE_MIB:-1500}" ]; then break; fi
    sleep 1
    i=$((i + 1))
  done
  # ---- wait for page-locked RAM to come back (default threshold 40 GB) ----
  i=0
  while [ "$i" -lt "${STRATA_RAM_WAIT_MAX_S:-90}" ]; do
    avail=$(awk '/^MemAvailable:/{print int($2/1048576)}' /proc/meminfo)
    if [ "$avail" -ge "${STRATA_LAUNCH_MIN_AVAIL_GB:-40}" ]; then break; fi
    sleep 1
    i=$((i + 1))
  done
fi

# ---- best effort: evict model files from the page cache before loading ----
sh /opt/strata/docker/drop-cache.sh >/dev/null 2>&1 || true

# ---- rewrite host paths in the run config to container paths ----
rules="/opt/strata/docker/path-rules/${engine}.sed"
if [ ! -f "$rules" ]; then
  echo "[launch] path rules not found: $rules" >&2
  exit 2
fi
out="/run/strata/${engine}-$(basename "$cfg" .json).json"
sed -f "$rules" "$cfg" > "$out"

# ---- optional --ple-io override (PLE/engram table I/O mode) ----
# The bundled run configs pin the n-gram table in RAM (--ple-io ram). Hosts
# with little free RAM can switch it: direct = unbuffered SSD reads (the
# engine default, table never in RAM, ~90 MB row cache), mmap = page-cache
# backed. Valid: direct|mmap|ram. Empty STRATA_PLE_IO keeps the config as-is.
ple_io="${STRATA_PLE_IO:-}"
if [ -n "$ple_io" ]; then
  case "$ple_io" in
    direct|mmap|ram) ;;
    *) echo "[launch] ignoring STRATA_PLE_IO='$ple_io' (valid: direct|mmap|ram)" >&2; ple_io="" ;;
  esac
fi
if [ -n "$ple_io" ]; then
  sed -i '/"--ple-io"/{n; s/"ram"/"'"$ple_io"'"/;}' "$out"
fi

cd "$ROOT" || exit 1
if [ "$engine" != "qwen38" ]; then
  # qwen38-0.2.11 keeps serve/ at the engine root; the other engines keep it
  # under terminal/ and need it on PYTHONPATH (same as the repo's launch scripts).
  export PYTHONPATH="$ROOT/terminal"
fi
export STRATA_ALLOWED_HOSTS="${STRATA_ALLOWED_HOSTS:-*}"

exec /opt/strata/.venv/bin/python "$SERVE" --engine strata --config "$out" --port "$port"
