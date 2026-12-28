#!/usr/bin/env bash
# Invoke from this directory or by absolute path. No installation or network access.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p models runs
export RMS_CORE="${RMS_CORE:-22}"
export RMS_DUTY="${RMS_DUTY:-.46}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [[ -n "${RELEASE:-}" ]]; then export PYTHONPATH="$RELEASE${PYTHONPATH:+:$PYTHONPATH}"; fi
cpu_python="${CPU_PYTHON:-python3}"
gpu_python="${GPU_PYTHON:-python3}"
run_scientific_cpu() {
    local tag=$1
    shift
    DEVICE_RMS=cpu "$cpu_python" guard.py "$tag" "$@" 2>&1 | tee "runs/$tag.log"
}
run_scientific_gpu() {
    local tag=$1
    shift
    DEVICE_RMS=gpu "$gpu_python" guard.py "$tag" "$@" 2>&1 | tee "runs/$tag.log"
}
action="${1:-help}"
shift || true
case "$action" in
    check)
        : "${RELEASE:?Set RELEASE to the absolute directory of challenges-eval v2.1.0}"
        key="${1:?Supply a candidate tag}"
        run_scientific_cpu "check_$key" "$RELEASE/challenge_evaluator.py" "models/$key.optiland.json" --challenge wide_angle --output "runs/check_$key.json"
        ;;
    audit)
        : "${RELEASE:?Set RELEASE to the absolute directory of challenges-eval v2.1.0}"
        key="${1:?Supply a candidate tag}"
        run_scientific_cpu compile release.py
        run_scientific_cpu "audit_$key" audit.py "$key"
        ;;
    cpu) run_scientific_cpu "$@" ;;
    gpu) run_scientific_gpu "$@" ;;
    *) echo 'Set CPU_PYTHON, GPU_PYTHON and RELEASE as needed. Options are check <tag>, audit <tag>, cpu <log_tag> script.py [args...], gpu <log_tag> script.py [args...].' ;;
esac
