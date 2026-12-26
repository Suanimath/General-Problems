#!/usr/bin/env bash
# Run small deterministic tests in separate processes. No production simulation or GPU.
set -eu -o pipefail
cd "$(dirname -- "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
host="$(mktemp -d)"
trap 'rm -rf "$host"' EXIT
export BAND_LIB="$host/band.so" FUSED_LIB="$host/advance.so" HARMONIC_LIB="$host/harmonic.so"
export MULTIRATE_LIB="$host/multirate.so" KF_LIB="$host/flow.so" CLIMATE_LIB="$host/climate.so"
compile_shared() {
    "$CXX" -std=c++17 -O3 -fPIC -shared -march=native -fno-math-errno \
          -ffp-contract=fast -Wall -Wextra "$1" "$FFT_LINK" -o "$2"
}
CXX="${CXX:-g++}"
FFT_LINK="${FFT_LINK:--lfftw3}"
compile_shared public_dns/speed.cpp "$BAND_LIB"
compile_shared fused/advance.cpp "$FUSED_LIB"
compile_shared harmonic/harmonic.cpp "$HARMONIC_LIB"
compile_shared multirate/multirate.cpp "$MULTIRATE_LIB"
compile_shared kf256/flow.cpp "$KF_LIB"
compile_shared climate/climate.cpp "$CLIMATE_LIB"
for group in phase two_wave audit_dns public_dns rollout refine long_run symmetry \
             fused harmonic multirate kf256 climate climate/independent high_re sweep edge \
             reference50 reference50/rk
do
    printf '\n%s\n' "$group"
    (cd "$group" && python -B -m pytest -p no:cacheprovider -q -rs test*.py)
done
python -B kf256/independent/selfcheck.py
"${SYMPY_PYTHON:-python}" -B sweep/proof.py
