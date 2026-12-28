#!/bin/bash
# Reads the newest deceased-estate notices from The Gazette, once a night, so that the weekly refresh does not
# depend on the site answering at one moment. Run it at any wake between 9pm and 7am UK time: it sends nothing if the
# notices were read in the past 12 hours, and a refusal is left for the next wake. A few requests a night.
# Prints one line: what was read, or why nothing was.
cd /home/user/NotOnTheMarket || exit 1
h=$(TZ=Europe/London date +%H); h=$((10#$h))
if [ $h -ge 7 ] && [ $h -lt 21 ]; then echo "notices: outside 9pm to 7am UK, nothing sent"; exit 0; fi
if pgrep -f "gazette_list.py" > /dev/null; then echo "notices: another read is running"; exit 0; fi
PYTHONPATH=research/src python3 research/src/gazette_list.py research/data/gazette deceased --since auto 2>&1 | tail -1
