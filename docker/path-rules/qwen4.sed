# Path rules for the qwen4 engine (qwen4 35b a3b patches + qwen4-q6k bundles).
# Applied by docker/launch-engine.sh with: sed -f <this file> <run.json>

# Engine tree - the qwen4 35b a3b patches run JSONs use the /path/to placeholder
s#/path/to/Strata-qwen4#/opt/strata/src/engine/qwen4#g
s#/mnt/models/strata/Strata-qwen4#/opt/strata/src/engine/qwen4#g

# Data placeholder: the bundle READMEs use /path/to/<dataset>; assume the
# dataset lives under the data mount with the same leaf name. Adjust if yours
# differs (mount over /opt/strata/docker/path-rules to customise).
s#/path/to/qwen4#/mnt/models/strata-data/qwen4#g

# CUDA toolkit dirs referenced by the run configs' lib_dirs
s#/home/test/cuda-12\.9#/usr/local/cuda-12.9#g
s#/path/to/cuda-12\.9#/usr/local/cuda-12.9#g

# Engine logs
s#/mnt/models/strata/run#/var/log/strata#g

# /mnt/models/strata-data/... is left untouched: it is your data mount.