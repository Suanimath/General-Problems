"""Independent checks using the divergence form and synthetic Hermitian data."""
import ctypes.util
import math

import numpy as np
import pytest

from solver import Grid, Operator, Stepper, ft, inv, truncate
from ring import Ring
from run import budget, diagnostics

BACKENDS = ["scipy"] + (["fftw"] if ctypes.util.find_library("fftw3") else [])


def random_field(n):
    v = truncate(ft(np.random.default_rng(403).normal(size=(n, n))), n)
    v[0, 0] = 0.
    return v


def divflux(w, n, order=0):
    g = Grid(len(w))
    uvw = np.stack((1j*g.y*w*g.iq, -1j*g.x*w*g.iq, w))
    out = np.zeros((2, n, n))
    for r in range(order+1):
        for j in range(r+1):
            factor = (1j*g.x)**(r-j)*(1j*g.y)**j
            u, v, omega = inv(truncate(uvw*factor, n))
            c = (g.width**2/12)**r/math.factorial(j)/math.factorial(r-j)
            out += c*np.stack((u*omega, v*omega))
    qx, qy = truncate(ft(out), g.n)
    return -1j*(g.x*qx+g.y*qy)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("model", ["bare", "ngm4", "ngm6", "visible"])
def test_convolution(backend, model):
    g = Grid(64, backend=backend)
    w = random_field(g.n)*g.g
    a, s = Operator(g, model)(w)
    if model == "visible":
        expected = g.g*divflux(w/g.g, 128)
    else:
        expected = divflux(w, 128, {"bare": 0, "ngm4": 2, "ngm6": 3}[model])
    total = a if s is None else a+s
    assert np.max(abs(total-expected)) < 2e-15
    assert abs(g.dot(w, a)) < 1e-14
    assert abs(g.dot(w*g.iq, a)) < 1e-14
    if model == "visible":
        assert abs(g.dot(w/g.g, total/g.g)) < 1e-14
        assert abs(g.dot(w*g.iq/g.g, total/g.g)) < 1e-14


@pytest.mark.parametrize("backend", BACKENDS)
def test_ring(backend):
    g = Grid(64, backend=backend)
    raw = random_field(g.n)
    model = Ring(g)
    h = model.ext
    z = model.extension(raw)
    assert np.all(z[~model.ring] == 0) and np.max(abs(z)) > 1e-8
    assert np.allclose(ft(inv(z)), z, atol=1e-15, rtol=0)
    assert not model.extension(0*raw).any()
    v = truncate(raw*(np.sqrt(g.q)/g.h)**2.5, h.n)
    first = divflux(truncate(raw, h.n)+z, 128)
    expected = g.g*truncate(first+.35*divflux(v, 128), g.n)
    assert np.max(abs(expected-model.total(g.g*raw))) < 1e-15
    assert np.max(abs(model.total(g.g*raw)-g.g*divflux(raw, 128))) > 1e-8
    assert np.max(abs(model.total(g.g*raw)-Ring(Grid(64)).total(g.g*raw))) < 1e-15


@pytest.mark.parametrize("scheme", ["E1", "AB2"])
def test_history_and_budget(scheme):
    dt = .0005
    g = Grid(32)
    st = Stepper(g, "ngm4", dt, scheme)
    w = random_field(g.n)
    prev_a = prev_s = None
    for _ in range(5):
        result = st.advance(w)
        new, actual, a, s = result
        expected = a if prev_a is None else 1.5*a-.5*prev_a
        expected = expected+(s if prev_s is None or scheme == "E1" else 1.5*s-.5*prev_s)
        assert np.max(abs(expected-actual)) < 5e-16
        b = budget(g, w, result, dt)
        for label in ("E", "Z"):
            assert abs(b[label+"_defect"]) < 2e-12
            change = (g.dot(new*(g.iq if label == "E" else 1), new)
                      -g.dot(w*(g.iq if label == "E" else 1), w))/(2*dt)
            assert abs(change-b[label+"_dt"]) < 1e-12
        prev_a, prev_s = a, s
        w = new


def test_forced_single_mode():
    g = Grid(64)
    w = g.force/(g.nu*16+g.drag)
    for model in ("bare", "ngm4", "ngm6", "visible"):
        s = Stepper(g, model, .0005)
        assert np.max(abs(s.advance(w)[0]-w)) < 1e-14
    d, _ = diagnostics(g, w, .0005)
    assert d["energy"] == pytest.approx(d["enstrophy"]/16)


def test_native_matches_numpy():
    import shutil
    if not shutil.which("cc") or not ctypes.util.find_library("fftw3"):
        pytest.skip("native DNS acceleration requires a C compiler and FFTW3")
    from native import Native
    for n in (32, 64, 128):
        g = Grid(n, filtered=False)
        slow = Stepper(g, "dns", .000125)
        fast = Native(g, .000125)
        a = b = random_field(n)
        for j in range(12):
            x, y = slow.advance(a), fast.advance(b)
            for ix in range(3):
                assert np.max(abs(x[ix]-y[ix])) < 1e-13
            a, b = x[0], y[0]


@pytest.mark.parametrize("backend", BACKENDS)
def test_dynamic_ring(backend):
    from ring import DynamicRing
    g = Grid(64, backend=backend)
    r = DynamicRing(g)
    raw = random_field(g.n)
    assert not np.any(r.total(0*raw))
    assert r.coefficient(np.zeros(g.shape)) == 0
    assert r.coefficient(r.b7*1.) == .75
    for decay in [0., 1., 2., 4.]:
        w = raw/(1+g.q)**(decay/2)
        value = r.total(w*g.g)/g.g
        z = g.dot(w, value)
        e = g.dot(w*g.iq, value)
        assert z <= 1e-14 and (e-z/r.limit) <= 1e-14
        # Direct divergence-form reconstruction, unconstrained and corrected.
        h = r.ext
        h1 = truncate(w, h.n)+1.5*r.extension(w)
        v = truncate(w*(np.sqrt(g.q)/g.h)**2.5, h.n)
        ref = truncate(divflux(h1, 128)+r.mu*divflux(v, 128), g.n)
        assert abs(g.dot(w, ref)-r.last["input_Z"]) < 1e-14
        assert np.max(abs(value-ref+r.last["nu"]*r.rate*w)) < 1e-14


@pytest.mark.parametrize("backend", BACKENDS)
def test_band_coefficient(backend):
    from ring import DynamicRing
    g = Grid(64, backend=backend)
    band = DynamicRing(g, regularized=True)
    old = DynamicRing(g)
    mag = np.zeros(g.shape)
    mag[0, 16] = 1.
    assert band.coefficient(mag) == old.coefficient(mag) == 0.
    mag[0, 29] = 1.e-12
    assert old.coefficient(mag) == .75
    assert 0 < band.coefficient(mag) < 1.e-17
    for size in (.1, 1., 2.):
        w = random_field(g.n)*size
        v = band.total(g.g*w)/g.g
        assert np.max(abs(band.total(size*w*g.g)/g.g-size**2*v)) < 1.e-13
        assert g.dot(w, v) <= 1e-13
        assert band.limit*g.dot(w*g.iq, v) - g.dot(w, v) < 1e-10
        a, b = Operator(g, "band")(w*g.g)
        assert np.max(abs(a+b-g.g*v)) < 1e-13
