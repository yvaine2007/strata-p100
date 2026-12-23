#!/bin/sh
# Container entrypoint: make sure an API key exists, then start llama-swap.
#
# Environment (all optional except where noted):
#   STRATA_KEY                 bearer token for the API (auto-generated if unset)
#   STRATA_DATA_DIR            data mount point, default /mnt/models/strata-data
#   STRATA_ALLOWED_HOSTS       passed through to the engines (default: *)
#   STRATA_LAUNCH_MIN_AVAIL_GB free-RAM threshold before a model may load (default 40)
set -eu

mkdir -p /var/log/strata /run/strata

if [ -z "${STRATA_KEY:-}" ]; then
  STRATA_KEY="str$(head -c 256 /dev/urandom | tr -dc 'A-Za-z0-9' | head -c 32)"
  export STRATA_KEY
  echo "[entrypoint] WARNING: STRATA_KEY is not set; generated API key: ${STRATA_KEY}" >&2
  echo "[entrypoint] Pass -e STRATA_KEY=*** to choose your own key." >&2
fi
export STRATA_KEY

echo "[entrypoint] llama-swap listening on 0.0.0.0:8080 (data dir: ${STRATA_DATA_DIR:-/mnt/models/strata-data})"
exec /opt/strata/bin/llama-swap \
  -config /opt/strata/docker/llama-swap-config.yaml \
  -listen 0.0.0.0:8080