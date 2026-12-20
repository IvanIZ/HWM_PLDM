#!/bin/bash
# Block until a detached run finishes, dies or stalls: tools/wait_run.sh <run_dir> <done_file> <progress_file> <stall_seconds> [pid_file]
# Exit 0 = done_file exists, 1 = process gone without it, 2 = progress_file not modified for stall_seconds.
RUN_DIR=$1; DONE=$2; PROGRESS=$3; STALL=$4; PIDFILE=${5:-$RUN_DIR/train.pid}
PID=$(cat "$PIDFILE")
START=$(date +%s)
while true; do
  if [ -e "$RUN_DIR/$DONE" ]; then echo "DONE $RUN_DIR/$DONE after $(( ($(date +%s) - START) / 60 )) min"; exit 0; fi
  if ! kill -0 "$PID" 2>/dev/null; then echo "DEAD pid $PID without $DONE"; tail -15 "$RUN_DIR"/*.log | cut -c1-300; exit 1; fi
  NOW=$(date +%s)
  if [ -e "$RUN_DIR/$PROGRESS" ]; then LAST=$(stat -c %Y "$RUN_DIR/$PROGRESS"); else LAST=$START; fi
  if [ $(( NOW - LAST )) -gt "$STALL" ]; then echo "STALL: $PROGRESS idle for $(( NOW - LAST )) s (pid $PID alive)"; free -g | sed -n 2p; exit 2; fi
  sleep 30
done
