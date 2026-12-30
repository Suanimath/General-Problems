#!/usr/bin/env bash
# Check on the host without initializing CUDA. Only "submit" queues work.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-check}" in
  check|submit)
    sha256sum -c --quiet optics_lab/inputs.sha256
    echo "Verified archived inputs."
    test "${1:-check}" = submit || exit 0
    cmd=${2:-paired1}
    case "$cmd" in confirm|rms1|doublet1|paired1|wide1) ;; *) echo "Unknown experiment $cmd" >&2; exit 2;; esac
    test -z "${GPUQ_JOB_ID:-}" || { echo "Do not queue inside a job"; exit 2; }
    : "${O6_ENV:?Set O6_ENV to the absolute path of the Python venv}"
    [[ "$O6_ENV" = /* && -x "$O6_ENV/bin/python" ]] || exit 2
    "$O6_ENV/bin/python" -m pip check
    command -v gpuq >/dev/null || { echo 'Install the GPUQ 2.0 scheduler first'; exit 2; }
    gpuq resources
    test -d "/run/user/$(id -u)" || { echo "Missing Linux user runtime"; exit 2; }
    grep -qsE '^(coretemp|k10temp)$' /sys/class/hwmon/*/name || { echo "CPU temperature sensor missing"; exit 2; }
    cd Optiland-WideAngle
    export O6_STAGE=optics_ram O6_BURST=1 O6_SLICED=1 RMS_DUTY=.08 O6_RAM=768M O6_VRAM=2G O6_SM=20
    exec bash ../o6submit.sh "w6resume${cmd}" ../optics_lab/labrun.py "$cmd"
    ;;
  collect)
    [[ "${2:-}" =~ ^[0-9]+$ ]] || exit 2
    python3 -B - "$2" <<'PY'
import json,sys,shutil
from pathlib import Path
uid=__import__('os').getuid()
job=sys.argv[1]
src=Path('/run/user')/str(uid)/('optics-lab-'+job)
dst=Path('optics_lab/results')/('j'+job)
meta=json.loads((src/'runs/metadata.json').read_text())
if str(meta['job'])!=job: raise SystemExit('Wrong job')
dst.mkdir(exist_ok=False)
for name in ('runs','models'):
    for p in (src/name).iterdir():
        if p.is_file() and not p.is_symlink() and p.suffix in ('.json','.csv'):
            with p.open('rb') as a,(dst/p.name).open('xb') as b: shutil.copyfileobj(a,b)
print(dst, 'completed:',meta.get('completed'),'changed:',meta.get('changed_sources'))
if not meta.get('completed') or meta.get('changed_sources'): raise SystemExit('Review incomplete or changed run')
PY
    ;;
  *) echo 'Usage: bash optics_lab/resume.sh check | submit [confirm|paired1|rms1|doublet1|wide1] | collect JOB_ID'; exit 2;;
esac
