#!/usr/bin/env bash
# Foreground supervisor for one small competition adapter. No CUDA.
set -euo pipefail
cd "$(dirname "$0")"
base="$PWD"
tag=$1
shift
[[ "$tag" =~ ^[wr]5rest_[a-zA-Z0-9_]+$ ]]
[[ "$1" =~ ^[wr]5rest_[a-zA-Z0-9_]+\.py$ ]]
export RMS_CORE=20 DEVICE_RMS=cpu RMS_TIMEOUT=25200 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py="${OPTICS_PYTHON:-$HOME/satellite/.venv/bin/python}"
guard="$base"/../../../Optiland-Doublet/guard.py
mkdir -p .work
exec 8>.work/tasklock
flock 8
if [[ "$1" == r5rest_* ]];then
    export SLOT=11 RMS_SAFE_DIR="$base/../../../Optiland-RMS/round3"
    set -- bridge.py "$@"
else
    cd "$base"/../../../Optiland-WideAngle
    export SLOT=13 RMS_SAFE_DIR="$PWD"
fi
# A preceding serial job may have exited under a memory event. Check
# after obtaining the lock, before the resource interlocks take over.
temperatures=()
for name in /sys/class/hwmon/hwmon*/name;do
    case "$(cat "$name")" in coretemp|k10temp) temperatures+=("$(dirname "$name")/temp1_input");; esac
done
(( ${#temperatures[@]} > 0 ))
stable=0
while (( stable < 4 ));do
    if [[ -e STOP || -e ../STOP || -e "$RMS_SAFE_DIR"/STOP ]];then exit 2;fi
    t=$(cat "${temperatures[@]}" | sort -nr | head -1)
    free=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
    if (( t <= 70000 && free > 8912896 ));then stable=$((stable+1));else stable=0;fi
    if (( stable < 4 ));then sleep 4;fi
done
exec "$py" "$guard" "$tag" "$@"

