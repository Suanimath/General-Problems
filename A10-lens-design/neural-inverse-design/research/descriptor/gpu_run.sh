#!/usr/bin/env bash
# Run one foreground task under the project guard. No scheduler or background process.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
: "${LDG:?clean upstream checkout}" "${LDGPY:?GPU venv python}" "${GG:?output root}" "${DG_CPUS:?comma-separated CPU IDs}"
label=${1:?new run label}
shift
[[ "$label" =~ ^[a-zA-Z0-9_-]+$ && "$GG" = /* && "$LDG" = /* && "$LDGPY" = /* ]]
export GP="$LDGPY"
export PYTHONPATH="$PWD:$PWD/../joint_design:$PWD/../cooke:$LDG"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export TF_NUM_INTEROP_THREADS=1 TF_NUM_INTRAOP_THREADS=1 LENS_LDGEA_EVALUATION_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg MPLCONFIGDIR="$GG/mpl"
nv="$("$GP" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/nvidia"
export CUDA_PATH="$nv/cuda_nvcc"
export LD_LIBRARY_PATH="$(printf '%s:' "$nv"/*/lib)"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH%:}"
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$CUDA_PATH"
export DG_GPU_UUID="$(nvidia-smi -i "${DG_GPU_INDEX:-0}" --query-gpu=uuid --format=csv,noheader)"
export CUDA_VISIBLE_DEVICES="$DG_GPU_UUID" NVIDIA_TF32_OVERRIDE=0
export JAX_PLATFORMS=cuda JAX_PLATFORM_NAME=cuda JAX_ENABLE_X64=1
export JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$GG/jax-cache" JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0.15
export CUPY_CACHE_DIR="$GG/cupy-cache"
mkdir -p "$GG" "$CUPY_CACHE_DIR" "$JAX_COMPILATION_CACHE_DIR" "$MPLCONFIGDIR"
case "${1:-}" in
    de_reference.py) export DG_DE_GPU="$GG/$label" ;;
    gpu_ldg.py|gpu_score.py|gpu_verify.py|gpu_diagnostic.py|gpu_psf.py|gpu_derivatives.py|gpu_reference.py|check_cross.py|check_cone.py|gpu_swap.py|gpu_enclose.py|gpu_archive.py|gpu_stability.py|check_gpu.py)
        script="$1"
        shift
        set -- "$script" "$GG/$label" "$@" ;;
    gpu_joint.py) ;;
    *) echo 'Choose a DG CUDA entry point' >&2; exit 2 ;;
esac
exec taskset -c "$DG_CPUS" nice -n 12 ionice -c 3 "$GP" -u gpu_guard.py "$GG/$label" "$@"
