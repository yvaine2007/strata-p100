# Path rules for the qwen38-0.2.11 engine (smart-iq3s + looped-qwen38-iq3s).
# Applied by docker/launch-engine.sh with: sed -f <this file> <run.json>

# Engine tree (exe = Strata-0.2.11/build-sm60/strata)
s#/mnt/models/strata/Strata-0\.2\.11#/opt/strata/src/engine/qwen38-0.2.11#g

# These bundles were written against a different host layout:
#   /home/test/Strata-data  -> data mount
#   /home/test/Strata       -> engine tree
# Order matters: the longer prefixes must come first.
s#/home/test/Strata-data#/mnt/models/strata-data#g

# The host's Strata-0.2.11/data/ held two files that are not at that location
# in the vendored engine tree:
#   draft_vocab_en.bin  - ships in-tree under src/split/data/; map to it
#   expert-profile.bin  - model-specific, NOT in the repo; put it under
#                         <data-mount>/qwen38-data/ (see docker/README-Docker.md)
s#/home/test/Strata/data/draft_vocab_en\.bin#/opt/strata/src/engine/qwen38-0.2.11/src/split/data/draft_vocab_en.bin#g
s#/home/test/Strata/data#/mnt/models/strata-data/qwen38-data#g

# Vision encoder borrowed from the qwen4 tree
s#/home/test/Strata/engine-cuda12/strata-vision#/opt/strata/src/engine/qwen4/build-vision/bin/strata-vision#g
s#/home/test/Strata#/opt/strata/src/engine/qwen38-0.2.11#g

# CUDA toolkit dirs referenced by the run configs' lib_dirs
s#/home/test/cuda-12\.9#/usr/local/cuda-12.9#g

# Engine logs
s#/mnt/models/strata/run#/var/log/strata#g

# /mnt/models/strata-data/... is left untouched: it is your data mount.