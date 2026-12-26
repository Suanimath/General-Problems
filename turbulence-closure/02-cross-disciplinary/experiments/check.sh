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
             sweep/independent mosaic mosaic2 mosaic3 transport transport/ring_fit reliability \
             reserve match deviator alternating halo cascade li50 companions feedback \
             reference50 reference50/rk reference50/rk/extra17
do
    printf '\n%s\n' "$group"
    (cd "$group" && python -B -m pytest -p no:cacheprovider -q -rs test*.py)
done
python -B kf256/independent/selfcheck.py
python -B transport/independent/test_archive.py -q
python -B transport/independent/algebra.py > "$host/transposed.json"
python -B -m reserve.source.selftest > "$host/member.json"
python -B reserve/independent/test_reserve.py -q
python -B match/independent/test_match.py -q
python -B temporal/selftest.py -q
python -B alternating/taps/verify.py
python -B halo/alias/check.py >"$host/halo-check.txt"
python -B halo/alias/proof_checks.py >"$host/halo-proof.txt"
cmp halo/alias/proof.txt "$host/halo-proof.txt"
for name in identities lattice checker
do
    python -B "alternating/precedents/$name.py" > "$host/tiles-$name.json"
done
python -B deviator/independent/selftest.py
python -B alternating/independent/selftest.py
python -B halo/independent/selftest.py
python -B -m cascade.blind.selftest -q
python -B cascade/prior/verify.py > "$host/triads.txt"
python -B cascade/independent/selftest.py -q
python -B li50/independent/selftest.py -q
python -B companions/reaudit/test_audit.py -q
python -B feedback/independent/selftest40.py -q
python -B feedback/strain/verify.py > "$host/strain.txt"
grep -qx PASS "$host/strain.txt"
for name in coefficients certificate starter start_certificate verify
do
    python -B "mosaic2/twostage/$name.py" > "$host/duo-$name.txt"
done
python -B deviator/bounds/certificate.py > "$host/stress-count.json"
python -B deviator/bounds/verify_stress.py > "$host/stress-check.json"
python -B deviator/bounds/radial_certificate.py
python -B deviator/bounds/jet_certificate.py
python -B deviator/bounds/orbit_rank.py > "$host/monomials.txt"
python -B deviator/peer/interpolation.py > "$host/interpolation.json"
cmp deviator/peer/interpolation.json "$host/interpolation.json"
python -B deviator/peer/check_stress.py > "$host/peer.json"
python -B mosaic3/suppression.py "$host/octagon.json"
python -B - "$host/octagon.json" <<'PY'
import json, sys, numpy as np
x, y = (json.load(open(p)) for p in [sys.argv[1], "mosaic3/synthetic.json"])
if x["grids"] != y["grids"]:
    raise ValueError("octagon support changed")
for d, r in zip(x["rates"], y["rates"], strict=True):
    if d["rule"] != r["rule"] or not np.allclose(d["relative"], r["relative"],
                                                  rtol=1.e-7, atol=1.e-13):
        raise ValueError("octagon convergence changed")
PY
python -B mosaic2/alternating/selection.py > "$host/selection-dyadic.json"
"${SYMPY_PYTHON:-python}" -B mosaic2/alternating/exact.py > "$host/rotation.json"
cmp mosaic2/alternating/certificate.json "$host/rotation.json"
python -B - "$host/selection-dyadic.json" <<'PY'
import sys,json,math
a,b=[json.load(open(p)) for p in [sys.argv[1],"mosaic2/alternating/selection.json"]]
if (not math.isclose(a.pop("error_at_point_57"),b.pop("error_at_point_57"),abs_tol=1.e-13)
        or a!=b):
    raise ArithmeticError("coefficient design changed")
PY
"${SYMPY_PYTHON:-python}" -B sweep/proof.py
"${SYMPY_PYTHON:-python}" -B mosaic/proof.py
for name in proof envelope
do
    "${SYMPY_PYTHON:-python}" -B "transport/root_design/$name.py" >"$host/$name.json"
done
for name in design probe
do
    python -B "transport/root_design/$name.py" >"$host/$name.json"
done
python -B - "$host" <<'PY'
from pathlib import Path
import json,sys
for name,ref in (("proof","certificates"),("envelope","envelope"),
                 ("design","selection"),("probe","scalar")):
    a=json.loads((Path(sys.argv[1])/(name+".json")).read_text())
    b=json.loads((Path("transport/root_design")/(ref+".json")).read_text())
    for label in ("mpmath","sympy"):
        if label in a or label in b:
            run,prior=a.pop(label),b.pop(label)
            if run!=prior:
                print(name,label,run,"reference",prior)
    if a!=b:
        raise ValueError((name,"unexpected certificate or scalar result"))
    print(name,"verified")
PY
