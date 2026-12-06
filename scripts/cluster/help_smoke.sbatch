#!/bin/bash
# Smoke test on 2 GPUs: the venv runs our configs, full-dataset norm stats for the full fine-tune, 200 FSDP train
# steps, and one checkpoint copied to /iris the way help_train.sbatch does it. Prints the step time for planning.
#SBATCH --job-name=help_smoke
#SBATCH --account=iris
#SBATCH --partition=iris
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH --output=/iris/u/ddjapri/help_robot/slurm/%x_%j.out
set -euo pipefail
source /iris/u/ddjapri/help_robot/repo/scripts/cluster/env.sh
trap 'rm -rf "$LOCAL"' EXIT
NGPU=$(nvidia-smi -L | wc -l)
echo "node $(hostname)  job $SLURM_JOB_ID  gpus $NGPU  $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
df -h /tmp /iris/u/ddjapri | tail -2
$PY -c "import jax, openpi, lerobot, torchcodec; print('jax', jax.__version__, jax.devices())"
stage_data
du -sh "$LOCAL/lerobot"
cd "$REPO"
$PY scripts/openpi_run.py norm-stats shelf --full --repo help/shelf_pi05 --root "$HELP"
$PY scripts/openpi_run.py train shelf --full --fsdp "$NGPU" --repo help/shelf_pi05 --root "$HELP" \
    --ckpt-root "$LOCAL/ckpt" --exp smoke --steps 200 --batch-size 16 --log-interval 20 --save-interval 200 \
    --keep-period 0 --num-workers 12 --overwrite
CKD=$LOCAL/ckpt/help_shelf_pi05_full/smoke
ls -la "$CKD"; du -sh "$CKD"/*
mkdir -p "$HELP/checkpoints/smoke"
copy_latest "$CKD" "$HELP/checkpoints/smoke" && ls "$HELP/checkpoints/smoke" && rm -rf "$HELP/checkpoints/smoke"
echo "SMOKE OK $(date)"
