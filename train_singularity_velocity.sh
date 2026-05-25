#!/usr/bin/env bash
singularity exec \
    -B "$PWD" \
    -B "$SCRATCH:/scratch" \
    -B "$HOME:/home" \
    --nv "$HOME/writable_container" \
    bash -c "source env_setup.sh && bash nap/scripts/velocity_train.sh"
echo "(velocity_train.sh): Training done."