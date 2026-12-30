#!/usr/bin/env bash
# Invoke one of the CPU-only measurement scripts under the parent resource guard.
# Example in round3: bash r5ast_run.sh r5ast_hlAudit r5ast_hl_audit.py
set -eu
cd "$(dirname "$0")"
tag=$1
shift
case "$tag" in
    r5ast_*) ;;
    *) printf '%s\n' "Use an r5ast_ label." >&2; exit 2 ;;
esac
case "$tag" in *[!_A-Za-z0-9.-]*) exit 2 ;; esac
case "$1" in r5ast_*.py) ;; *) exit 2 ;; esac
P=${P:-$HOME/satellite/.venv/bin/python}
export RMS_CORE=20 RMS_TIMEOUT=25200 SLOT=11 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
mkdir -p runs models
while :; do
    if [ -e STOP ] || [ -e ../STOP ]; then exit 1; fi
    available=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
    # guard.py independently validates temperatures, host and device telemetry,
    # CPU usage, free RAM and disk both before launch and throughout execution.
    if [ "$available" -ge 8200000 ]; then break; fi
    sleep 5
done
exec "$P" ../../Optiland-Doublet/guard.py "$tag" "$@" >>"runs/$tag.log" 2>&1

