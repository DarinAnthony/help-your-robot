#!/bin/bash
# pi0.5 full fine-tune on the shelf demos, sharded over every GPU in the job (FSDP). Submit e.g.
#   sbatch help_train.sbatch                      # 4x H200 (default)
#   sbatch --gres=gpu:h200:2 help_train.sbatch
# Env overrides: EXP (run name), STEPS, BATCH, EMA, INIT (a finished run to continue: a new EXP starts from INIT's newest
# checkpoint, train state included, with the LR schedule stretched to the new STEPS). Checkpoints go to node-local disk; each finished one is copied to
# $HELP/checkpoints once (newest 2 kept), again before the wall-clock kill, and at the end. A resubmitted run with the
# same EXP resumes from the newest copy.
#SBATCH --job-name=help_train
#SBATCH --account=iris
#SBATCH --partition=iris
#SBATCH --gres=gpu:h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=320G
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:USR1@900
#SBATCH --output=/iris/u/ddjapri/help_robot/slurm/%x_%j.out
set -euo pipefail
source /iris/u/ddjapri/help_robot/repo/scripts/cluster/env.sh
EXP=${EXP:-full1}; STEPS=${STEPS:-8000}; BATCH=${BATCH:-128}; EMA=${EMA:-0.99}; SAVE=${SAVE:-2000}; INIT=${INIT:-}
NGPU=$(nvidia-smi -L | wc -l)
CFG=help_shelf_pi05_full
echo "node $(hostname)  job $SLURM_JOB_ID  gpus $NGPU  exp $EXP  steps $STEPS  batch $BATCH  $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
df -h /tmp /iris/u/ddjapri | tail -2
stage_data
DEST=$HELP/checkpoints/$CFG/$EXP
CKD=$LOCAL/ckpt/$CFG/$EXP
mkdir -p "$(dirname "$CKD")" "$DEST"     # openpi creates $CKD itself, and refuses an existing one unless resuming
RESUME=""
LAST=$(ls "$DEST" | grep -E '^[0-9]+$' | sort -n | tail -1 || true)
if [ -n "$LAST" ]; then mkdir -p "$CKD"; rsync -a "$DEST/$LAST" "$CKD/"; RESUME=--resume; echo "resuming from step $LAST"
elif [ -n "$INIT" ]; then
    SRC=$HELP/checkpoints/$CFG/$INIT; LAST=$(ls "$SRC" | grep -E '^[0-9]+$' | sort -n | tail -1)
    mkdir -p "$CKD"; rsync -a "$SRC/$LAST" "$CKD/"; RESUME=--resume; echo "continuing $INIT from step $LAST"
fi
cd "$REPO"
$PY scripts/openpi_run.py train shelf --full --fsdp "$NGPU" --ema "$EMA" --repo help/shelf_pi05 --root "$HELP" \
    --ckpt-root "$LOCAL/ckpt" --exp "$EXP" --steps "$STEPS" --batch-size "$BATCH" --log-interval 50 \
    --save-interval "$SAVE" --keep-period "$SAVE" --num-workers 16 $RESUME &
TRAIN=$!
( while sleep 300; do copy_latest "$CKD" "$DEST"; done ) &
WATCH=$!
trap 'echo "wall-clock warning $(date +%T)"; copy_latest "$CKD" "$DEST"' USR1
trap 'kill $WATCH 2>/dev/null || true; copy_latest "$CKD" "$DEST"; rm -rf "$LOCAL"' EXIT
# wait returns early when USR1 arrives; keep waiting until training has really exited, then take its status
while kill -0 $TRAIN 2>/dev/null; do wait $TRAIN || true; done
RC=0; wait $TRAIN || RC=$?
echo "TRAIN EXIT $RC $(date)"
exit $RC
