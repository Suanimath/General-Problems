#!/usr/bin/env bash
# Matched design controls. Run each independently in the locked scoring environment.
set -eu
case "$1" in
  same)
    export RIM_SCALE=1.00003 RIM_EXTRA=.00010
    "$PYTHON" guard.py fit_same reserves.py models/bassarab models/same .00020 .00015 0 4.07998 49.50015 >runs/fit_same.log 2>&1
    ;;
  center)
    "$PYTHON" guard.py fit_center reserves.py models/haf54 models/center .05 .002 1 4.0 50. >runs/fit_center.log 2>&1
    ;;
  *) exit 2 ;;
esac
bash fine.sh "$1" >"runs/$1.log" 2>&1
head -n 2 "runs/audit$1.log"
