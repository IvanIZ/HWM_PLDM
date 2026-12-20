#!/bin/bash
# Unattended level-1 sequence: train, then check the best and the final export.
# tools/chain_level1.sh <level-1 config> <run name> <steps>
# WAIT_PATTERN=<pgrep -f pattern> first waits until no such process has run for a minute (another job on the GPU).
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/../env.sh"
cd "$HWM_REPO"
MACHINE=hwm_pusht/configs/spark.json
RUN_DIR=$(python -c "import json; print(json.load(open('$MACHINE'))['models_root'])")/pusht/$2
if [ -n "${WAIT_PATTERN:-}" ]; then
  QUIET=0
  while [ $QUIET -lt 3 ]; do if pgrep -f "$WAIT_PATTERN" > /dev/null; then QUIET=0; else QUIET=$((QUIET + 1)); fi; sleep 20; done
  echo "no '$WAIT_PATTERN' process since a minute, $(date -u +%H:%M:%S) UTC"
fi
python -u hwm_pusht/scripts/train_level1.py --machine $MACHINE --config "$1" --run-dir "$RUN_DIR" --steps "$3"
for EXPORT in wm_best wm_final; do
  python -u hwm_pusht/scripts/check_level1.py --machine $MACHINE --level1-run "$RUN_DIR" --export $EXPORT.pt --noisy-tag dinowm_val --out "$RUN_DIR/check_$EXPORT.json"
done
echo CHAIN_DONE
