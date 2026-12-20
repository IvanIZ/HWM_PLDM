# Source before running anything of hwm_pusht (pusht conda env). wm-dagger is checked out beside this repository.
source ~/miniforge3/etc/profile.d/conda.sh && conda activate pusht
export HWM_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export WM_DAGGER_ROOT=$(dirname "$HWM_REPO")/wm-dagger
export PYTHONPATH=$HWM_REPO:$WM_DAGGER_ROOT/src:$WM_DAGGER_ROOT/scripts${PYTHONPATH:+:$PYTHONPATH}
