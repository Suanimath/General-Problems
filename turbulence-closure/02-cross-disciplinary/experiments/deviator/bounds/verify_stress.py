"""Reproducible real-field and exact-arithmetic checks. Synthetic data only."""
from __future__ import annotations

import json
from math import factorial
from pathlib import Path
import sys

import numpy as np
import scipy
from scipy import fft

import certificate
import stress

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    import factor
finally:
    sys.path.pop(0)


def triads(w, d, cells):
    """Unordered distinct nonzero modes in signed Cartesian coordinates."""
    k = len(w)//2
    modes = [(a,b) for a in range(-k,k+1) for b in range(-k,k+1) if w[b,a]]
    out = np.zeros_like(w)
    s = (np.pi*cells/k)**2/24
    for i,(a,b) in enumerate(modes):
        p2 = a*a+b*b
        for c,e in modes[i+1:]:
            if abs(a+c) >= k or abs(b+e) >= k:
                continue
            q2 = c*c+e*e
            t = -2*s*(a*c+b*e)
            kernel = (a*e-b*c)*(p2-q2)/(p2*q2)
            kernel *= sum(t**j/factorial(j) for j in range(d+1))
            out[b+e,a+c] += kernel*w[b,a]*w[e,c]
    return out


def raw(w, d, cells, m, bits):
    """Independent full-complex layout, with controllable FFT precision and padding."""
    k = len(w)//2
    modes = np.arange(-k,k+1)
    complex_type = np.complex64 if bits == 32 else np.complex128
    tmp = np.zeros((m,m), dtype=complex_type)
    ix = np.ix_(modes, modes)
    tmp[ix] = w[ix]
    f = stress.features(2*k,m,d,cells,False).astype(complex_type)
    fields = fft.ifft2(tmp*f, norm="forward", workers=1).real
    a,b = fft.fft2(stress.quadratics(fields), norm="forward", workers=1)
    assert a.dtype == b.dtype == complex_type
    waves = np.rint(np.fft.fftfreq(m)*m).astype(fields.dtype)
    x,y = waves[None,:], waves[:,None]
    out = (x*y*a+(y*y-x*x)*b)[ix]
    out[[0,-1]] = 0.
    out[:, [0,-1]] = 0.
    return np.fft.ifftshift(out)


def relative(a,b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))


def random_check():
    rng = np.random.default_rng(241226)
    records = []
    for n, width, outer in ((6,.5,False), (10,2.,True), (12,4.,True),
                            (16,1.,False), (32,2.,True), (64,2.,True), (128,2.,False)):
        w = np.fft.fft2(rng.normal(size=(n+1,n+1)), norm="forward")
        w[0,0] = 0.
        if not outer:
            k = n//2
            w[k:k+2] = 0.
            w[:,k:k+2] = 0.
        for d in range(4):
            y = stress.calculate(w,d,width)
            r = factor.calculate(w,d,width,outer)
            other = raw(w,d,width,2*n+1,64)
            stats = dict(n=n, width=width, outer=outer, degree=d, mixed=relative(y,r),
                         wider_grid=relative(y,other))
            assert max(stats["mixed"],stats["wider_grid"]) < 3.e-13
            if n <= 16:
                exact = triads(w,d,width)
                stats["triads"] = relative(y,exact)
                assert stats["triads"] < 1.e-13
            assert y[0,0] == 0 and not y[n//2:n//2+2].any() and not y[:,n//2:n//2+2].any()
            records.append(stats)
    return records


def diagnostic():
    records = []
    # Only two perpendicular modes: every degree gives the same exact answer.
    for n in (32, 64, 128, 256):
        w = np.zeros((n+1,n+1), dtype=complex)
        w[0,1], w[0,-1] = -.5j, .5j
        w[-2,0] = w[2,0] = 1.2
        exact = triads(w,0,2.)
        for d in (0, 2, 3):
            for bits in (32, 64):
                value = raw(w,d,2.,3*n//2,bits)
                residue = value[exact == 0]
                records.append(dict(n=n, degree=d, bits=bits, relative=relative(value,exact),
                                    spurious_max=float(np.max(abs(residue)))))
    return records


def alias():
    # psi = cos(4x+y). Correct advection vanishes. At m=11 the product at
    # (8,2) folds onto the retained mode (-3,2); at m=12 it folds to x=-4.
    w = np.zeros((9,9), dtype=complex)
    w[1,4] = w[-1,-4] = 8.5
    assert not triads(w,0,2.).any()
    a,b = [raw(w,0,2.,m,64) for m in (11,12)]
    assert abs(a[2,-3] - 27.5) < 1.e-12 and abs(b).max() < 1.e-12
    return dict(n=8, p=[4,1], image=[-3,2], m11_false_mode=float(a[2,-3].real),
                m12_max_abs=float(abs(b).max()))


def verify():
    return dict(versions=dict(numpy=np.__version__,scipy=scipy.__version__),
                exact=certificate.verify(), random=random_check(),
                resolution=diagnostic(), alias=alias())


if __name__ == "__main__":
    print(json.dumps(verify(),indent=2,sort_keys=True,allow_nan=False))
