#!/bin/sh
# Best-effort page-cache eviction for Strata model files (no root needed;
# dd's iflag=nocache asks the kernel to discard the file's cached pages).
# Adapted from the repo's strata-drop-cache scripts. Point STRATA_DATA_DIR at
# your data mount if it differs from the default.
DATA="${STRATA_DATA_DIR:-/mnt/models/strata-data}"
for f in "$DATA"/*/*.gguf "$DATA"/*/*/*.gguf "$DATA"/*/*/*/*.gguf \
         "$DATA"/*/pack/*.bin "$DATA"/*/packs/*/*.bin "$DATA"/*/engram/*.gguf; do
  [ -f "$f" ] && dd if="$f" iflag=nocache count=0 status=none 2>/dev/null
done
exit 0