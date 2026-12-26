"""Independent pair summation and API boundary probes. Synthetic inputs only."""
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import factorial
from pathlib import Path
import sys
import warnings

import numpy as np


source = Path(__file__).resolve().parents[1] / "bounds" / "stress.py"
spec = spec_from_file_location("reviewed_stress", source)
stress = module_from_spec(spec)
previous = sys.dont_write_bytecode
sys.dont_write_bytecode = True
try:
    spec.loader.exec_module(stress)
finally:
    sys.dont_write_bytecode = previous


def direct(w, d, cells):
    """Sum ordered pairs, with the factor 1/2 from symmetrization."""
    n = len(w)-1
    k = n//2
    z = np.arange(-k, k+1)
    x, y = (a.reshape(-1, 1) for a in np.meshgrid(z, z))
    q = x*x + y*y
    psi = w[np.ix_(z, z)].reshape(-1, 1)/np.where(q, q, 1)
    dot = x*x.T + y*y.T
    cross = x*y.T - y*x.T
    s = (2*np.pi*cells/n)**2 / 24
    pol = sum((-2*s*dot)**j / factorial(j) for j in range(d+1))
    pair = .5*cross*(q-q.T)*pol*(psi*psi.T)
    kx, ky = x+x.T, y+y.T
    keep = (abs(kx) < k) & (abs(ky) < k)
    out = np.zeros(w.shape, np.complex128)
    np.add.at(out, (ky[keep], kx[keep]), pair[keep])
    return out


def probes():
    w = np.zeros((9, 9), np.int64)
    w[0, [1, -1]] = w[[2, -2], 0] = 1
    reference = stress.calculate(w.astype(np.complex128), 0)[2, 1]
    if abs(reference+1.5) > 1e-13:
        raise ArithmeticError("unexpected two-mode result")
    # Report, rather than hard-code, the current treatment of unsupported inputs.
    report = {"complex128_real_part": float(reference.real)}
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        try:
            y = stress.calculate(w, 0)
            report["int_input"] = dict(dtype=str(y.dtype), real_part=float(y[2, 1].real))
        except (TypeError, ValueError) as exc:
            report["int_input"] = type(exc).__name__
        report["int_warnings"] = [w.category.__name__ for w in seen]
    try:
        report["fractional_degree_matches_3"] = bool(np.array_equal(
            stress.features(8, 12, 1.5), stress.features(8, 12, 3)))
    except (TypeError, ValueError) as exc:
        report["fractional_degree_matches_3"] = type(exc).__name__
    return report


def verify():
    rng = np.random.default_rng(87206)
    errors = [0.]*4
    cases = 0
    for n in (6, 8, 10, 18, 20):
        # Length n+1 keeps both signs of n/2, including on the outer edges.
        w = np.fft.fft2(rng.normal(size=(n+1, n+1)), norm="forward")
        w[0, 0] = 0
        for cells in (.375, 2., 3.7):
            for d in range(4):
                ref = direct(w, d, cells)
                out = stress.calculate(w, d, cells)
                err = float(np.max(abs(out-ref))/np.max(abs(ref)))
                if not err < 5e-13:
                    raise ArithmeticError((n, cells, d, err))
                errors[d] = max(errors[d], err)
                cases += 1
    return dict(stress_sha256=sha256(source.read_bytes()).hexdigest(),
                numpy=np.__version__, cases=cases, max_relative_sup=errors,
                boundary=probes())


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
