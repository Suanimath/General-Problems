#!/usr/bin/env bash
# Queue one guarded, GPU-only experiment from its own design directory.
set -eu
root=$(cd "$(dirname "$0")" && pwd)
export DEVICE_RMS=gpu NVIDIA_TF32_OVERRIDE=0 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export RMS_DUTY=${RMS_DUTY:-.12} RMS_TIMEOUT=${RMS_TIMEOUT:-3600} O6_SLICED=${O6_SLICED:-1}
unset RMS_CORE
if [ -z "${O6_ENV:-}" ]; then
    for d in /tmp/gp-cfd.*/env; do
        if [ -x "$d/bin/python" ]; then O6_ENV=$d; break; fi
    done
fi
py="${O6_ENV:?Set O6_ENV to the local CuPy virtual environment}/bin/python"
nv=$(echo "$O6_ENV"/lib/python*/site-packages/nvidia)
test -d "$nv/cuda_nvrtc/lib" && test -x "$py" || exit 10
export CUDA_PATH=$nv/cuda_runtime LD_LIBRARY_PATH=$nv/cuda_runtime/lib:$nv/cuda_nvrtc/lib:$nv/nvjitlink/lib:$nv/cufft/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH="$root" CUPY_CACHE_DIR="$HOME/.cupy/kernel_cache"
tag=$1
shift
test -d runs && test -e "$1" || exit 11
gpuq submit --device gpu --cpus 1 --ram "${O6_RAM:-1G}" --vram "${O6_VRAM:-2G}" --sm "${O6_SM:-20}" --priority normal --no-retry --name "$tag" -- "$py" "$root/o6gate.py" "$tag" "$@"
