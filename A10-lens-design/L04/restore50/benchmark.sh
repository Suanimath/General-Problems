#!/bin/bash
set -eu
base=$(cd "$(dirname "$0")" && pwd)
work=${1:?provide a new working directory}
mkdir -p "$work"
cd "$work"
work=$PWD
if [ ! -d source ]; then
  git clone https://github.com/ArjunTeh/automated_lens_design.git source
  git -C source checkout --detach 16c6dd6c0db7067120a92a368df47be5459c7331
fi
if [ ! -d restore50-env ]; then
  uv venv --python 3.11 restore50-env
fi
py=$work/restore50-env/bin/python
uv pip install -r "$base/requirements.lock" --python "$py"
uv pip check --python "$py"
"$py" "$base/test_verify.py"
cd source
steps=${2:-500}
out="$work/seed1-$steps"
test ! -e "$out" || { echo "Output exists: $out"; exit 1; }
/usr/bin/time -l "$py" -u "$base/run.py" "$out" "$steps" 2>"$out.time"
status=0
"$py" "$base/verify.py" "$out" || status=1
"$py" "$base/replay.py" "$out/archive.json" || status=1
"$py" "$base/diagnose.py" "$out/archive.json" || status=1
exit "$status"
