#!/usr/bin/env bash
# Run from round3 with the pinned judge environment and the earlier C++ libraries.
# Use an unused q4-prefixed run name to keep the historical outputs.
set -euo pipefail
: "${PYTHON:?Set PYTHON to the locked CPU Python interpreter}"
: "${RELEASE:?Set RELEASE to the v2.1.0 judge source directory}"
tag="${1:-q4Recheck}"
[[ "$tag" =~ ^q4[A-Za-z0-9_]+$ ]] || exit 2
export SLOT=11 DEVICE_RMS=cpu RMS_CORE="${RMS_CORE:-19}" RMS_DUTY=.17
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$RELEASE:${PYTHONPATH:-}"
mkdir -p runs models
run_q4_experiment() {
    local stage="$1"
    shift
    local log="runs/$tag$stage.log"
    if [[ -e "$log" || -e "models/$tag$stage.npz" || -e "runs/$tag$stage.json" ]]; then
        printf 'Previous result exists for %s%s\n' "$tag" "$stage" >&2
        exit 3
    fi
    "$PYTHON" ../../Optiland-Doublet/guard.py "$tag$stage" "$@" >"$log" 2>&1 || {
        tail -n 15 "$log" >&2
        return 1
    }
    tail -n 4 "$log"
}
[[ -e q4_adj.so ]] || run_q4_experiment BuildCPU q4_cpu.py build
[[ -e q4_ball_core.so ]] || run_q4_experiment BuildBall q4_ball.py build
[[ -e q4_pivot_core.so ]] || run_q4_experiment BuildPivot q4_pivot.py build
run_q4_experiment Verify q4_verify.py
if [[ "${2:-verify}" == "search" ]]; then
    run_q4_experiment Anchor q4_anchors.py fixed2 "${tag}Anchor" 11
    run_q4_experiment Schur q4_pivot.py "${tag}Schur" "${tag}Anchor" .75 2.1 .16865 012543 16000000000 0 1 2
    run_q4_experiment Follow q4_follow.py "${tag}Follow" "${tag}Schur" 3 1
    run_q4_experiment Third q4_cubic.py compute "${tag}Third" "${tag}Anchor" .002 2
    run_q4_experiment Fourth q4_curv.py "${tag}Fourth" "${tag}Third"
    run_q4_experiment Trust q4_trust.py "${tag}Trust" "${tag}Fourth" .8 2.5 .036 .32 .16865 012543 4200000000
    run_q4_experiment Spectral q4_spectral.py "${tag}Spectral" "${tag}Anchor" 1060 13579
    run_q4_experiment Blocks q4_superpose.py "${tag}Blocks" "${tag}Spectral" 480
    run_q4_experiment Comparison q4_recheck.py "$tag"
fi
