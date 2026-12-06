# Iris (Stanford SC) environment for help! pi0.5 jobs. Sourced by the sbatch scripts in this folder.
# Cluster rules (SC staff, 2026-12-03/04): heavy I/O on the node's /tmp, not /iris NFS; small caches may stay on /iris.
export HELP=/iris/u/ddjapri/help_robot
export REPO=$HELP/repo
export PY=/iris/u/ddjapri/xemb-vla/.venv/pi05-gpu/bin/python   # openpi pins JAX 0.5.3: do not upgrade
export OPENPI_DATA_HOME=/iris/u/ddjapri/openpi_data              # pi05_base weights, read once per job
export JAX_COMPILATION_CACHE_DIR=$HELP/jax_cache                 # small; fine on /iris
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export TF_CPP_MIN_LOG_LEVEL=1
# the venv's openpi is xemb-vla's vendored copy, whose config module imports molmo_spaces from the xemb-vla checkout
export XEMB_IRIS=/iris/u/ddjapri/xemb-vla
export PYTHONPATH=$REPO:$XEMB_IRIS${PYTHONPATH:+:$PYTHONPATH}
export MOLMOSPACES_EXPECT_ACCELERATOR=gpu
export PYTHONUNBUFFERED=1
export LOCAL=/tmp/$USER/help_$SLURM_JOB_ID                     # node-local disk: data, caches, checkpoints
export HF_HOME=$LOCAL/hf MPLCONFIGDIR=$LOCAL/mpl WANDB_DIR=$LOCAL/wandb
mkdir -p "$LOCAL" "$HF_HOME" "$MPLCONFIGDIR" "$WANDB_DIR" "$JAX_COMPILATION_CACHE_DIR"
stage_data() {   # copy the LeRobot datasets to local disk once per job
    mkdir -p "$LOCAL/lerobot/help"
    rsync -a "$HELP/lerobot/help/" "$LOCAL/lerobot/help/"
    export HF_LEROBOT_HOME=$LOCAL/lerobot
}
# Copy the newest *finished* checkpoint (orbax renames <step>.orbax-checkpoint-tmp-* to <step> when done) from $1 to
# $2, once per step, via a partial dir so a killed copy is never mistaken for a checkpoint; keep the newest 2 on /iris.
copy_latest() {
    local src=$1 dst=$2 latest old
    latest=$(ls "$src" 2>/dev/null | grep -E '^[0-9]+$' | sort -n | tail -1 || true)   # no match is not an error (set -e, pipefail)
    [ -n "$latest" ] && [ ! -d "$dst/$latest" ] || return 0
    echo "copying checkpoint $latest to $dst  $(date +%T)"
    rsync -a "$src/$latest/" "$dst/.partial_$latest/" && mv "$dst/.partial_$latest" "$dst/$latest"
    for old in $(ls "$dst" | grep -E '^[0-9]+$' | sort -n | head -n -2 || true); do rm -rf "$dst/$old"; done
}
