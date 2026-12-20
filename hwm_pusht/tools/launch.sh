#!/bin/bash
# Detached job in the hwm_pusht environment: tools/launch.sh <out_dir> <name> <command...>
# Writes <out_dir>/<name>.pid and <out_dir>/<name>.log and returns at once.
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/../env.sh"
OUT=$1; NAME=$2; shift 2
mkdir -p "$OUT"
cd "$HWM_REPO"
setsid nohup "$@" > "$OUT/$NAME.log" 2>&1 < /dev/null &
echo $! > "$OUT/$NAME.pid"
echo "pid $(cat "$OUT/$NAME.pid") log $OUT/$NAME.log"
