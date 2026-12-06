#!/bin/bash
# Checks the simulator on a GPU node piece by piece: imports, a bare MuJoCo EGL renderer, then the shelf env.
#SBATCH --job-name=sim_debug
#SBATCH --account=iris
#SBATCH --partition=iris
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0:20:00
#SBATCH --output=/iris/u/ddjapri/help_robot/slurm/%x_%j.out
source /iris/u/ddjapri/help_robot/repo/scripts/cluster/env.sh
SIM=$HELP/sim
SIMPY=/iris/u/ddjapri/miniforge3/envs/mlspaces/bin/python
export XEMB=$SIM/xemb-vla-kitchen HOMEBODY_ROOT=$SIM/homebody
export MLSPACES_ARTIFACT_ROOT=$SIM/artifact MLSPACES_ASSETS_DIR=$SIM/artifact/assets MLSPACES_CACHE_DIR=$SIM/artifact/assets
export SRC_KITCHEN_TWIN_DIR=$SIM/artifact/src_kitchen_twin NLTK_DATA=$SIM/artifact/nltk_data
export PYTHONPATH=$REPO/pi05:$XEMB:$REPO:$XEMB_IRIS/third_party/openpi/packages/openpi-client/src
export PYTHONFAULTHANDLER=1
cd "$REPO"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"; nvidia-smi -L
ls /usr/share/glvnd/egl_vendor.d /etc/glvnd/egl_vendor.d 2>&1
ldconfig -p | grep -E "libEGL|libOSMesa|libGL\.so" | head
echo "== 1 imports (no GL)"
MUJOCO_GL=disable $SIMPY -c "import mujoco, openpi_client; from helpsim.tasks import shelf_pnp; print('imports ok', mujoco.__version__)" 2>&1 | tail -15
echo "== 2 shelf env without rendering"
MUJOCO_GL=disable $SIMPY -c "
from helpsim.pi05_shelf import ShelfRollout
import numpy as np
ro = ShelfRollout('tomato', render=False); ro.env.reset(np.random.default_rng(90000)); print('env ok', ro.env.start_obj[0])" 2>&1 | tail -15
for GL in egl osmesa; do
  for DEV in "" 0; do
    echo "== 3 bare renderer MUJOCO_GL=$GL MUJOCO_EGL_DEVICE_ID=$DEV"
    env MUJOCO_GL=$GL PYOPENGL_PLATFORM=$GL ${DEV:+MUJOCO_EGL_DEVICE_ID=$DEV} $SIMPY -c "
import mujoco
m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><light pos=\"0 0 1\"/><geom size=\".1\"/></worldbody></mujoco>')
r = mujoco.Renderer(m, 64, 64); d = mujoco.MjData(m); r.update_scene(d); print('render ok', r.render().mean())" 2>&1 | tail -8
  done
done
echo "== 4 xemb gl_driver"
MUJOCO_GL=egl $SIMPY -c "
from molmo_spaces.renderer import gl_driver as g
print(g.egl_vendor_files()); print(g.find_libegl_nvidia())
r = g.ensure_nvidia_egl_vendor() if hasattr(g, 'ensure_nvidia_egl_vendor') else None; print('ensure ->', r)
import os; print({k: v for k, v in os.environ.items() if 'EGL' in k or 'GLVND' in k})" 2>&1 | tail -12
echo "== 5 shelf env with rendering (egl)"
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl $SIMPY -c "
from helpsim.pi05_shelf import ShelfRollout
import numpy as np
ro = ShelfRollout('tomato'); ro.env.reset(np.random.default_rng(90000)); f = ro.env.decision_frames(); print('frames ok', {k: v.shape for k, v in f.items()})" 2>&1 | tail -15
echo DONE
