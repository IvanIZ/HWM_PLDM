#!/bin/bash
# Unattended sequence on a trained level 1: cache its latents, then per HWM config train level 2 and evaluate closed loop.
# tools/chain_level2.sh <level-1 run name> <export, e.g. wm_best.pt> <hwm config>...
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/../env.sh"
cd "$HWM_REPO"
MACHINE=hwm_pusht/configs/spark.json
RUN=$1; EXPORT=$2; shift 2
RUN_DIR=$(python -c "import json; print(json.load(open('$MACHINE'))['models_root'])")/pusht/$RUN
HWM=$(python -c "import json; print(json.load(open('$MACHINE'))['hwm_root'])")
python -u hwm_pusht/scripts/build_latents.py --machine $MACHINE --level1-run "$RUN_DIR" --export "$EXPORT"
for CONFIG in "$@"; do
  NAME=${RUN}__$(basename "$CONFIG" .json)
  python -u hwm_univtac/scripts/train_level2.py --machine $MACHINE --config "$CONFIG" --level1-run "$RUN_DIR" --export "$EXPORT" --run-dir "$HWM/level2/$NAME"
  python -u hwm_pusht/scripts/evaluate.py --machine $MACHINE --config "$CONFIG" --level1-run "$RUN_DIR" --export "$EXPORT" \
    --level2 "$HWM/level2/$NAME/hwm_level2_best.pt" --out "$HWM/eval/$NAME"
done
echo CHAIN_DONE
