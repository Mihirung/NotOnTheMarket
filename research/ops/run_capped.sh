#!/bin/bash
# Run a command under a memory cap, logging its peak, so a runaway job fails by itself instead of taking others with it.
#   run_capped.sh <GB> <log> <command...>
GB=$1; LOG=$2; shift 2
ulimit -v $((GB * 1024 * 1024))
"$@" > "$LOG" 2>&1 &
PID=$!
PEAK=0
while kill -0 $PID 2>/dev/null; do
  R=$(awk '/VmRSS/{print $2}' /proc/$PID/status 2>/dev/null); [ -n "$R" ] && [ "$R" -gt "$PEAK" ] && PEAK=$R
  sleep 2
done
wait $PID; echo "exit $? peak_rss_gb $(awk -v p=$PEAK 'BEGIN{printf "%.1f", p/1048576}')" >> "$LOG"
