#!/bin/bash
# pi0.5 rollouts in sim on one GPU node: the policy server (with backbone features, helpsim/pi05_features.py) and
# several simulator workers that talk to it over localhost, rendering with EGL on the same GPU. Submit e.g.
#   sbatch help_rollouts.sbatch                                   # trees, every object, nominal
#   SMOKE=1 sbatch --time=1:00:00 help_rollouts.sbatch            # one tree, to test the setup
#   KIND=episodes MODES="nominal weak_grip" N=20 sbatch help_rollouts.sbatch
# Env overrides: EXP/STEP (checkpoint), RUN (output name), KIND (trees|episodes), MODES, OBJECTS, N (starts per
# object), SAMPLES (chunks per decision for the spread), NW (parallel simulator workers), SEED0.
# Output: $HELP/rollouts/$RUN/<mode>/<object>/ (scripts/pi05_rollouts.py), copied from node-local disk every 10 min and
# at the end; a resubmitted run with the same RUN skips the starts already written.
#SBATCH --job-name=help_rollouts
#SBATCH --account=iris
#SBATCH --partition=iris
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=/iris/u/ddjapri/help_robot/slurm/%x_%j.out
set -euo pipefail
source /iris/u/ddjapri/help_robot/repo/scripts/cluster/env.sh
EXP=${EXP:-full1}; RUN=${RUN:-$EXP}; KIND=${KIND:-trees}; SAMPLES=${SAMPLES:-5}; NW=${NW:-12}; SEED0=${SEED0:-90000}
MODES=${MODES:-nominal}; N=${N:-30}
OBJECTS=${OBJECTS:-"tomato egg drumstick wooden_ball banana waffle sponge duster tape orange metal_spoon orange@3 wooden_ball@3 tomato@2"}
if [ -n "${SMOKE:-}" ]; then MODES=nominal; OBJECTS=tomato; N=1; NW=1; SAMPLES=2; RUN=smoke_$SLURM_JOB_ID; fi
CFG=help_shelf_pi05_full
SRC=$HELP/checkpoints/$CFG/$EXP
STEP=${STEP:-$(ls "$SRC" | grep -E '^[0-9]+$' | sort -n | tail -1)}
echo "node $(hostname)  job $SLURM_JOB_ID  ckpt $EXP/$STEP  run $RUN  $KIND  modes [$MODES]  N $N  samples $SAMPLES  $(date)"

# the weights (params) and norm stats (assets) only, on local disk
CK=$LOCAL/ckpt/$CFG/$EXP/$STEP
mkdir -p "$CK"
rsync -a "$SRC/$STEP/params" "$SRC/$STEP/assets" "$CK/"
echo "staged checkpoint $(du -sh "$CK" | cut -f1)  $(date +%T)"

cd "$REPO"
XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 $PY scripts/openpi_run.py serve shelf --full --repo help/shelf_pi05 --root "$HELP" \
    --ckpt-root "$LOCAL/ckpt" --exp "$EXP" --step "$STEP" --features --port 8000 > "$LOCAL/server.log" 2>&1 &
SERVER=$!

# the simulator: xemb-vla's kitchen worktree and assets copied from the Mac (help_robot/sim), its conda env
SIM=$HELP/sim
SIMPY=/iris/u/ddjapri/miniforge3/envs/mlspaces/bin/python
export XEMB=$SIM/xemb-vla-kitchen HOMEBODY_ROOT=$SIM/homebody
export MLSPACES_ARTIFACT_ROOT=$SIM/artifact MLSPACES_ASSETS_DIR=$SIM/artifact/assets MLSPACES_CACHE_DIR=$SIM/artifact/assets
export SRC_KITCHEN_TWIN_DIR=$SIM/artifact/src_kitchen_twin NLTK_DATA=$SIM/artifact/nltk_data
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
SIMPATH=$REPO/pi05:$XEMB:$REPO:$XEMB_IRIS/third_party/openpi/packages/openpi-client/src   # openpi_client: pure Python

OUT=$LOCAL/out/$RUN
DEST=$HELP/rollouts/$RUN
mkdir -p "$OUT" "$DEST"
rsync -a "$DEST/" "$OUT/"                 # resume: starts already written are skipped
sync_out() { rsync -a "$OUT/" "$DEST/"; }
( while sleep 600; do sync_out; done ) &
SYNC=$!
trap 'echo "wall-clock warning $(date +%T)"; sync_out' USR1
trap 'kill $SYNC $SERVER 2>/dev/null || true; sync_out; cp "$LOCAL/server.log" "$DEST/server_$SLURM_JOB_ID.log" || true; rm -rf "$LOCAL"' EXIT

for i in $(seq 180); do    # loading and compiling takes a few minutes
    if grep -q "^serving" "$LOCAL/server.log" && $SIMPY -c "import socket; socket.create_connection(('localhost', 8000), 2)" 2>/dev/null; then break; fi
    kill -0 $SERVER 2>/dev/null || { echo "server died"; tail -40 "$LOCAL/server.log"; exit 1; }
    sleep 10
done
grep "^serving" "$LOCAL/server.log"

# one worker per (mode, object), NW at a time; each logs to $OUT/<mode>/<object>.log
for m in $MODES; do for o in $OBJECTS; do echo "$m $o"; done; done > "$LOCAL/jobs.txt"
export OUT KIND N SAMPLES SEED0 SIMPY SIMPATH
xargs -P "$NW" -L 1 bash -c 'mkdir -p "$OUT/$0"; PYTHONPATH=$SIMPATH $SIMPY scripts/pi05_rollouts.py "$KIND" \
    --policy ws://localhost:8000 --out "$OUT/$0" --mode "$0" --objects "$1" --episodes "$N" --samples "$SAMPLES" \
    --seed0 "$SEED0" > "$OUT/$0/$1.log" 2>&1; echo "$0 $1 exit $? $(date +%T): $(tail -1 "$OUT/$0/$1.log")"' \
    < "$LOCAL/jobs.txt" &
WORK=$!
while kill -0 $WORK 2>/dev/null; do wait $WORK || true; done
RC=0; wait $WORK || RC=$?
echo "ROLLOUTS EXIT $RC $(date)"
exit $RC
