#!/bin/bash
# Keeps the session awake while tonight's planning download runs: run it as a tracked background command.
# Exits when tonight's allowance (290 requests) is used, when the 18:00 to 06:00 UK window closes, or when the
# download has ended. Starts the download first if it is not running. Prints one line of state at the end.
cd /home/user/NotOnTheMarket
S=${QM_SCRATCH:-$(ls -dt /tmp/claude-0/*/*/scratchpad /tmp/claude-0/*/scratchpad 2>/dev/null | head -1)}
pgrep -f "scratchpad/planit_run.sh" > /dev/null || { setsid nohup bash $S/planit_run.sh > /dev/null 2>&1 < /dev/null & disown; sleep 5; }
night() { date -u -d '12 hours ago' +%F; }                     # as planit_fetch.State.night(): noon to noon, UTC
used() { python3 -c "import json; print(json.load(open('research/data/planning/state.json'))['requests'].get('$1', 0))" 2>/dev/null; }
why="time limit"
while true; do
  n=$(night); u=$(used "$n")
  if [ "${u:-0}" -ge 290 ]; then why="all 290 requests for the night are done"; break; fi
  h=$(TZ=Europe/London date +%H); h=$((10#$h))
  if [ $h -ge 6 ] && [ $h -lt 18 ]; then why="the 18:00 to 06:00 UK window is closed"; break; fi
  if ! pgrep -f planit_fetch.py > /dev/null && ! pgrep -f "scratchpad/planit_run.sh" > /dev/null; then why="the download has ended"; break; fi
  sleep 30
done
python3 -c "import json; s = json.load(open('research/data/planning/state.json')); print('$why; requests by night:', dict(list(s['requests'].items())[-3:]), '| units done:', len(s['done']))"
