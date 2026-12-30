#!/usr/bin/env bash
# Single guarded CPU job. Do not run concurrently with another D5GC worker.
set -euo pipefail
cd "$(dirname "$0")"
: "${P:=$HOME/satellite/.venv/bin/python}"
: "${E:=/tmp/rms-official-1227}"
: "${O:=/tmp/optiland-61f096bbf038b29a19681aabda5a061bf839b40c}"
: "${D:=/tmp/rmsdeps}"
export PYTHONPATH="$E:$O:$D"
export MPLBACKEND=Agg DEVICE_RMS=cpu RMS_CORE=20 RMS_TIMEOUT=25200
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
tag="$1"
shift
case "$tag" in
    d5gc_*) ;;
    *) echo "Use a d5gc_ tag" >&2; exit 2 ;;
esac
case "$1" in
    d5gc_*.py) ;;
    *) echo "Use a d5gc_ module" >&2; exit 2 ;;
esac
while [ "$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)" -lt 8130000 ]; do
    if [ -e STOP ] || [ -e ../STOP ]; then exit 2; fi
    sleep 3
done
"$P" guard.py "$tag" "$@" >>"runs/$tag.log" 2>&1

