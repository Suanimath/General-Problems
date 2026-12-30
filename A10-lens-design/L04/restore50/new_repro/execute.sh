#!/bin/bash
# Inside new_repro. A CUDA call must be launched by GPUQ.
set -euo pipefail
cd "$(dirname "$0")"
: "${RESTORE_ENV:?absolute path to the Python virtual environment}"
mode=${1:?cpu or cuda}
name=${2:?unique run name}
n=${3:-500}
phase=${4:-opt}
[[ "$name" =~ ^[A-Za-z0-9_-]+$ && "$n" =~ ^[0-9]+$ ]]
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 RMS_CORE=20
export RMS_TIMEOUT=${RMS_TIMEOUT:-42000} RMS_SAFE_DIR="$PWD/../../../Optiland-RMS/round3"
export JAX_PLATFORMS="$mode" XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TF_NUM_INTEROP_THREADS=1 TF_NUM_INTRAOP_THREADS=1
export TMPDIR="$PWD/.work/tmp_$name" JAX_COMPILATION_CACHE_DIR="$PWD/.work/cache_$mode"
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1 JAX_COMPILATION_CACHE_MAX_SIZE=125829120
mkdir -p runs "$TMPDIR" "$JAX_COMPILATION_CACHE_DIR"
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false"
py="$RESTORE_ENV/bin/python"
site="$RESTORE_ENV/lib/python3.12/site-packages"
case "$mode" in
cuda)
    : "${GPUQ_JOB_ID:?CUDA requires a gpuq job}" "${RESTORE_NV:?path to nvidia CUDA12 wheels}"
    export DEVICE_RMS=gpu
    export LD_LIBRARY_PATH="$(echo "$RESTORE_NV"/*/lib | tr ' ' ':'):${LD_LIBRARY_PATH:-}"
    export XLA_FLAGS="$XLA_FLAGS --xla_gpu_cuda_data_dir=$site/nvidia/cuda_nvcc"
    export PATH="$site/nvidia/cuda_nvcc/bin:$PATH"
    export RMS_DUTY=${RMS_DUTY:-.27}
    ;;
cpu)
    export CUDA_VISIBLE_DEVICES='' DEVICE_RMS=cpu
    # Exclude installed CUDA plugins even during import on the CPU worker.
    mkdir -p .work/cpu
    for x in "$site"/*; do
        bn=$(basename "$x")
        case "$bn" in jax_cuda*|jax_plugins|nvidia*|*pth|cupy*|cuda*|__pycache__) continue;; esac
        if [[ ! -e .work/cpu/"$bn" ]];then ln -s "$x" .work/cpu/"$bn"; fi
    done
    export PYTHONPATH="$PWD/.work/cpu" RMS_DUTY=1
    py=/usr/bin/python3
    ;;
*) echo 'need cpu or cuda' >&2; exit 2;;
esac
# The supervisor sets low priority, affinity and thermal/memory interlocks.
exec "$py" ../../../Optiland-Doublet/guard.py "${name}_${phase}" workflow.py "$mode" "$name" "$n" "$phase"
