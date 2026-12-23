# Path rules for the nemochonk engine (nemochonk-95b-ud-q4-k-xl / -q8-k-xl).
# Applied by docker/launch-engine.sh with: sed -f <this file> <run.json>

# Engine tree (exe = Strata-nemochonk/build-nemochonk-sm60/strata-nemochonk)
s#/mnt/models/strata/Strata-nemochonk#/opt/strata/src/engine/nemochonk#g

# CUDA toolkit dirs referenced by the run configs' lib_dirs
s#/home/test/cuda-12\.9#/usr/local/cuda-12.9#g

# Engine logs
s#/mnt/models/strata/run#/var/log/strata#g

# Vision encoder: the run configs point strata-vision-pixtral at a separate
# llama.cpp-nemochonk tree; this image builds the equivalent CPU encoder from
# the vendored engine tree (terminal/tools/vision -> build-vision/bin/).
s#/mnt/models/strata/llama\.cpp-nemochonk/build-cpu/bin/strata-vision-pixtral#/opt/strata/src/engine/nemochonk/build-vision/bin/strata-vision#g

# /mnt/models/strata-data/... is left untouched: it is your data mount.
