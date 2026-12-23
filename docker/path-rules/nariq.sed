# Path rules for the qwen4-nariq engine (qwen4-35b-a3b-nariq/run/*.json).
# Applied by docker/launch-engine.sh with: sed -f <this file> <run.json>
# Mount over /opt/strata/docker/path-rules to customise without rebuilding.

# Engine tree (exe, cwd)
s#/mnt/models/strata/Strata-qwen4-nariq#/opt/strata/src/engine/qwen4-nariq#g

# The nariq run config borrows files from the qwen4 tree:
#   terminal/data/draft_vocab_en.bin and build-vision/bin/strata-vision
s#/mnt/models/strata/Strata-qwen4#/opt/strata/src/engine/qwen4#g

# CUDA toolkit dirs referenced by the run configs' lib_dirs
s#/home/test/cuda-12\.9#/usr/local/cuda-12.9#g

# Engine logs
s#/mnt/models/strata/run#/var/log/strata#g

# /mnt/models/strata-data/... is left untouched: it is your data mount.