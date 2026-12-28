#!/usr/bin/env bash
set -eu
key="$1"
py="${PYTHON:-python3}"
: "${RELEASE:?Set RELEASE to the absolute path of challenges-eval v2.1.0}"
export PYTHONPATH="$RELEASE${PYTHONPATH:+:$PYTHONPATH}"
"$py" guard.py "rel_$key" "$RELEASE/challenge_evaluator.py" "models/$key.optiland.json" --challenge rms --output "runs/rel_$key.json" >"runs/rel_$key.log" 2>&1
head -8 "runs/rel_$key.json"
"$py" guard.py "phys_$key" physical_check.py "$key" >"runs/phys_$key.log" 2>&1
head -7 "runs/phys_$key.log"
"$py" guard.py "window_$key" window.py "$key" >"runs/window_$key.log" 2>&1
tail -4 "runs/window_$key.log"
"$py" guard.py "fft_$key" diffraction.py 100 128,256 "$key" >"runs/fft_$key.log" 2>&1
tail -5 "runs/fft_$key.log"
