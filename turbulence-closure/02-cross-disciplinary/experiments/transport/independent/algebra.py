"""Synthetic numerical checks. No archives, parameter files, CUDA or time benchmarks."""
from contextlib import contextmanager
from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from numpy.linalg import norm

from host_kernels import HERE, Host, compile_host, extract, law
from direct import diagnostic, fixture
from law import Model


def require(ok, message):
    if not ok:
        raise ArithmeticError(message)


@contextmanager
def synthetic():
    """Replace all fitted parameters, including the otherwise file-backed JH split."""
    def load(src, n, *args):
        layer = np.arange(n//2) / n
        return SimpleNamespace(gain=1.-.5*layer, extra=.8*layer,
                               jh_lambda=.02/(n//2)**4, jh_gamma=10.)

    def ring(src, n, method):
        a = load(src, n)
        return a.gain, a.extra

    rows = [dict(source=s, n=n, method=m, normal=i, center=.6, slope=.03*i/n)
            for s in law.SOURCES for n in law.SIZES for m in ("line", "ring", "joint")
            for i in range(n//2)]
    with patch.multiple(law, load=load, ring_fit=ring, read=lambda _: rows):
        yield


def steps(compiled, src, n, settings, x, frames=1):
    e = Host(compiled, src, n, settings, len(x))
    e.begin(x)
    y = e.segment(frames)
    count = e.calls*(e.nf+1) + e.refreshes*(2+4/e.m if settings.folded else 4)
    if settings.method == "ring":
        count *= (25/24)**2*np.log(e.m)/np.log(1.5*n)
    require(abs(count/settings.fft_count(n, frames)-1)<1.e-12, "FFT accounting")
    largest = 0.
    for i, field in enumerate(x):
        ref, proposed = diagnostic(src, settings, field, settings.k*frames)
        err = norm(y[:, i]-ref[1:])/norm(ref[1:])
        require(err<2.e-11 and not e.obs[i, 5], (src, n, settings, err))
        require(proposed == e.obs[i, 19] and
                int(settings.guard)*proposed == e.obs[i, 7], "projection mismatch")
        largest = max(largest, err)
    return float(largest), int(e.obs[:, 7].sum())


def matrix(compiled):
    result = {}
    for src, n, k in [("case1", 32, 16), ("kf", 32, 16), ("kf", 64, 16), ("case1", 128, 12)]:
        x = np.stack([fixture(n, 300+i) for i in range(1 if n == 128 else 2)])
        errors = []
        for m in law.METHODS:
            for scheme in ("if4", "wide4", "rk4"):
                ring = m in law.RINGS
                p = Model(m, k, scheme=scheme, angular=m in ("ring", "line", "joint"),
                          every=4 if ring and scheme == "wide4" else 1,
                          folded=m == "line" and scheme != "if4",
                          mapping="symmetric" if not ring and scheme == "wide4" else "clock")
                errors.append(steps(compiled, src, n, p, x)[0])
        result[f"{src}_{n}"] = dict(cases=len(errors), max_relative=max(errors))
    return result


def forcing_and_sign(compiled):
    """W=cos x + cos 2y gives J=3 sin(x) sin(2y) / 2."""
    triad, shear = [], []
    for n in law.SIZES:
        p = Model("visible", 16, cap=0., guard=False)
        e = Host(compiled, "kf", n, p, 1)
        x = np.zeros_like(e.w)
        x[0, 0, 1] = x[0, 2, 0] = x[0, -2, 0] = .5
        e.bracket(x, True)
        target = np.zeros_like(e.out)
        target[0, -2, 1], target[0, 2, 1] = .375, -.375
        triad.append(np.max(abs(target-e.out/e.r)))
    for src, axis, nu, period in (("kf", 1, .001, 570*np.pi/1792),
                                  ("case1", 0, .00005, .25)):
        for m in ("visible", "ngm6"):
            n = 32
            e = Host(compiled, src, n, Model(m, 16, cap=0., guard=False), 1)
            x = np.zeros_like(e.w)
            if axis:
                x[0, 4, 0] = x[0, -4, 0] = -.25
            else:
                x[0, 0, 4] = -.25
            e.begin(x)
            end = e.segment()[-1]
            d = .1+16*nu
            f = -2.*np.exp(-16*(4*np.pi/n)**2/24.)
            expected = -.25*np.exp(-period*d)-np.expm1(-period*d)*f/d
            shear.append(np.max(abs(end-(x!=0)*expected)))
    require(max(triad+shear)<1.e-12, "triad or single shear")
    return dict(triad=float(max(triad)), forcing=float(max(shear)))


def switch(compiled):
    """Copy only persistent state. A failed second member must remain censored."""
    x = np.stack([fixture(32, 300), .01*fixture(32, 300)])
    errors = {}
    for m in ("line", "ring", "visible", "ngm6", "jh", "joint"):
        p = Model(m, 16, every=4 if m in law.RINGS else 1, scheme="wide4",
                  folded=m == "line", cap=.15)
        q = replace(p, k=32, cap=.075)
        first, second = (Host(compiled, "kf", 32, c, 2) for c in (q, p))
        first.begin(x)
        a = first.segment()
        require(first.obs[0, 5] == 0 and first.obs[1, 5] == 32, "failure time")
        for name in ("w", "obs", "stress", "acc"):
            getattr(second, name)[:] = getattr(first, name)
        b = second.segment()
        v = second.obs
        require(v[1, 4] == v[1, 5] == 32 and v[0, 4] == 48 and not b[:, 1].any(),
                "failed member restarted")
        y, n1 = diagnostic("kf", q, x[0], 32)
        z, n2 = diagnostic("kf", p, y[-1], 16)
        err = max(norm(a[:, 0]-y[1:])/norm(y), norm(b[:, 0]-z[1:])/norm(z))
        require(err<1.e-10 and v[0, 7] == n1+n2, (m, err))
        errors[m] = float(err)
    return errors


def guarded(compiled):
    x = 2.*fixture(32, 300)[None]
    out = {}
    for m in ("line", "ring", "visible", "ngm6", "joint"):
        p = Model(m, 4, every=4 if m in law.RINGS else 1, folded=m == "line",
                  cap=0., scheme="wide4")
        err, count = steps(compiled, "kf", 32, p, x, frames=2)
        require(count>1, "inactive guard")
        out[m] = dict(relative=err, corrections=count)
    for scale, failure in [(10., 1), (.01, 4)]:
        e = Host(compiled, "kf", 32, Model("visible", 4, cap=0.), 1)
        e.begin(scale*fixture(32, 300)[None])
        y = e.segment()
        require(e.obs[0, 5] == failure and not y[failure-1:].any(), "failure latch")
    return out


def order(compiled):
    x = fixture(32, 302)[None]
    out = {}
    for scheme in ("if4", "wide4"):
        endpoints = []
        for k in (16, 32, 64, 128, 256):
            p = Model("joint", k, cap=0., guard=False, scheme=scheme)
            e = Host(compiled, "case1", 32, p, 1)
            e.begin(x)
            endpoints.append(e.segment()[-1])
        err = np.array([norm(u-endpoints[-1]) for u in endpoints[:-1]])
        slope = np.log2(err[:-1]/err[1:])
        require(np.all(abs(slope-4.)<.25), (scheme, slope))
        out[scheme] = dict(errors=err.tolist(), estimated_order=slope.tolist())
    return out


def calibration():
    """Compare batched contractions using a NumPy backend with per-frame fits."""
    from transfer import square, resize, jacobian, ft
    from angular import fit, radial, directional, raw_bracket
    scope = dict(cp=np, np=np, radial=radial, square=square)
    scope.update(extract(HERE/"device_fit.py", ["crop", "triple", "contraction", "group"],
                         scope=scope))
    rhs, errors = [], []
    for N, n in [(64, 32), (128, 64), (256, 128)]:
        data = np.random.default_rng(314).normal(size=(4, N, N))
        w, target = scope["triple"](data, n)
        direct = []
        for sample in data:
            field = resize(ft(sample), N)
            field[0, 0] = 0.
            direct.append((resize(field, n), jacobian(field, n)))
        rhs.append(np.max(abs(target-np.stack([v for _, v in direct]))))
        for m in ("joint", "ring", "line"):
            def bracket(x):
                return jacobian(x, n) if m == "joint" else raw_bracket(x, m)
            j = np.stack([bracket(a) for a in w])
            table = scope["group"](n, len(w), scope["contraction"](w, target, j))
            ref = np.mean([directional(a, v, bracket(a)) for a, v in direct], axis=0)
            errors.extend(np.max(abs(x-y)) for x, y in zip(fit(table)[:4], fit(ref)[:4]))
    require(max(rhs)<1.e-13 and max(errors)<1.e-10, "batched calibration")
    return dict(max_rhs=float(max(rhs)), max_coefficient=float(max(errors)))


def run():
    with synthetic():
        kernels = {s: compile_host(s) for s in ("if4", "wide4")}
        return dict(matrix=matrix(kernels), analytic=forcing_and_sign(kernels),
                    switch=switch(kernels), guarded=guarded(kernels), time=order(kernels),
                    calibration=calibration())


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))

