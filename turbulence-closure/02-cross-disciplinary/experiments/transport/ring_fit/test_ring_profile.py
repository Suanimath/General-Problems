"""Synthetic checks of the raw Jacobian, regression signs, and training table."""
import csv

import numpy as np
import pytest

from ring_profile import HERE, METHODS, canonical, raw_bracket
from calibrate import SIZES, check, coefficients, directional
from line_reference import ring as legacy_line, quadratic, unit
from transfer import ft, grid, inv, jacobian, rates, resize, square


def random_state(n,seed=175):
    x = np.random.default_rng(seed).standard_normal((n,n))
    y = resize(ft(x),n)
    y[0,0] = 0.
    return y


def independent_bracket(w, method):
    """Literal Fourier operations equivalent to analyze through crop in operators.cu.

    Independent of the phase_grid and line_reference routines used by raw_bracket.
    """
    n = len(w)
    k = n//2
    m = 25*n//16 if method == "ring" else 3*k
    y = np.rint(np.fft.fftfreq(n)*n).astype(int)[:,None]
    x = np.arange(k+1)[None,:]
    mult = np.where(x,2.,1.)
    power = mult*abs(w)**2
    cx = 2*np.sum(w[:,1:]*w[:,:-1].conj())
    cy = np.sum(mult*w*np.roll(w,1,axis=0).conj())
    shift = np.exp(1j*(np.angle(cx)*x+np.angle(cy)*y))
    def soft(v):
        a = min(1.,4096*abs(v)/power.sum())
        return a*(2-a)
    taper = soft(cx)*soft(cy)
    eps = np.sum(power*((x*x+y*y)/k**2)**1.5)/16

    u = np.arange(m//2+1)[None,:]
    v = np.rint(np.fft.fftfreq(m)*m).astype(int)[:,None]
    q = (u*u+v*v).astype(float)
    radius = np.maximum(u,abs(v))
    shell = (radius >= k) & (radius < (17*n//32 if method == "ring" else k+1))
    d = (q/k**2)**.75
    alpha = 1/np.sqrt(np.maximum(1.,q))
    base = np.zeros_like(q,dtype=complex)
    iy,ix = np.where(radius < k)
    base[iy,ix] = (w*shift.conj())[v[iy,0],ix]
    a = np.fft.irfft2(1j*np.array([u*alpha,v*alpha])*d*base,norm="forward")
    t = eps/(eps+(a*a).sum(axis=0))
    b = np.fft.rfft2(t*a)
    coefficient = 1.5*taper/(t*t).sum()
    z = coefficient*1j*(u*b[0]+v*b[1])*alpha
    base[shell] = z[shell]/d[shell]
    x,y = np.broadcast_arrays(u,v)
    iq = 1/np.maximum(1.,q)
    px,py,wx,wy = np.fft.irfft2(1j*np.stack((x*iq,y*iq,x,y))*base,norm="forward")
    result = np.fft.rfft2(px*wy-py*wx)/(m*m)
    visible = np.zeros_like(w)
    visible[v[iy,0],ix] = result[iy,ix]
    visible[0,0] = 0.
    return visible*shift


@pytest.mark.parametrize("n",SIZES)
@pytest.mark.parametrize("method",METHODS)
def test_literal_operator_and_translation(n,method):
    w = random_state(n)
    original = w.copy()
    out = raw_bracket(w,method)
    expected = independent_bracket(w,method)
    np.testing.assert_allclose(out,expected,atol=8.e-15,rtol=1.e-12)
    factor = unit(n,(.4131,-.733))
    np.testing.assert_allclose(raw_bracket(w*factor,method),out*factor,atol=1.e-14,rtol=2.e-12)
    assert not out[0,0] and not out[:,n//2].any() and not out[n//2].any()
    np.testing.assert_array_equal(w,original)
    aligned,z,p = canonical(w,method)
    k = n//2
    radius = np.maximum(grid(len(z))[0],abs(grid(len(z))[1]))
    assert np.all(z[radius<k] == 0)
    assert np.all(z[radius>=(17*n//32 if method=="ring" else k+1)] == 0)
    assert np.max(abs(z)) > 1.e-6
    np.testing.assert_allclose(out,quadratic(aligned,z,2*n)*p,atol=8e-15,rtol=1.e-12)
    if method=="line":
        np.testing.assert_allclose(out,quadratic(w,legacy_line(w),2*n),atol=8.e-15,rtol=1.e-12)


def test_wrap_hits_only_rejected_nyquist():
    # Modes (K,0)+(K,1) generate (2K,1), aliased to (-K,1) on the 3K grid.
    n,k,m = 32,16,48
    z = np.zeros((m,m//2+1),dtype=complex)
    z[0,k],z[1,k] = 1.,1j
    x,y,_,iq = grid(m)[:4]
    a,b,c,d = inv(np.array((1j*x*iq*z,1j*y*iq*z,1j*x*z,1j*y*z)))
    uncut = ft(a*d-b*c)
    np.testing.assert_allclose(abs(uncut[-1,k]),1/(k*(k*k+1)),rtol=1.e-12)
    w = np.zeros((n,k+1),dtype=complex)
    crop = quadratic(w,z,m)
    assert not crop[:,-1].any() and not crop[k].any()
    assert np.max(abs(crop)) > 0
    np.testing.assert_allclose(crop,quadratic(w,z,2*n),atol=1.e-16)


@pytest.mark.parametrize("method",METHODS)
def test_zero_and_vanishing_phase(method):
    w = np.zeros((32,17),dtype=complex)
    np.testing.assert_array_equal(raw_bracket(w,method),w)
    w[0,2],w[2,4] = 1.,.5j
    assert not canonical(w,method)[1].any()
    np.testing.assert_allclose(raw_bracket(w,method),jacobian(w,len(w)),atol=3e-15)


def test_weighted_joint_fit_and_old_rates():
    w = random_state(32)
    n = len(w)
    raw = raw_bracket(w,"ring")
    target = .79*raw-.026*w
    old = rates(w,target)
    np.testing.assert_allclose(directional(w,target,jacobian(w,n)),old,rtol=1.e-13,atol=1.e-16)
    s = directional(w,target,raw).sum(axis=-1)
    assert abs(s[7].sum()) > 1.e-5
    g,a = coefficients(s,"joint")
    assert g[0]==1. and a[0]==0.
    np.testing.assert_allclose(g[1:],.79,atol=5e-15)
    np.testing.assert_allclose(a[1:],.026,atol=5e-15)
    # Verify the diagnostic against an arbitrary non-optimal Jacobian in mode space.
    gains = np.linspace(.77,1,n//2)
    loss = np.linspace(-.02,.31,n//2)
    normal,_,valid,weight,_ = square(n)
    i = normal[valid]
    err = target[valid]-(gains[i]*raw[valid]-loss[i]*w[valid])
    result = check(s,gains,loss)
    np.testing.assert_allclose(result["residual"],np.sum(weight[valid]*abs(err)**2),atol=1.e-16)


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def test_table_and_original_transfer():
    params = read(HERE/"layers.csv")
    assert list(params[0]) == ["source","n","method","normal","gain","extra"]
    assert len(params)==448
    for source in ("case1","kf"):
        for n in SIZES:
            for name in METHODS:
                subset = [r for r in params if r["method"]==name and r["source"]==source
                          and int(r["n"])==n]
                assert [int(r["normal"]) for r in subset]==list(range(n//2))
                assert float(subset[0]["gain"])==1. and float(subset[0]["extra"])==0.
                assert all(.5 <= float(r["gain"]) <= 1 and float(r["extra"]) >= -.05
                           for r in subset)
    key = lambda r:(r["source"],r["n"],r["partition"])
    baseline = {key(r):r for r in read(HERE.parent/"fit"/"check.csv") if r["method"]=="joint"}
    for r,d in zip(read(HERE/"check.csv"),read(HERE/"diagnostics.csv"),strict=True):
        assert key(r)==key(d)
        np.testing.assert_allclose(float(d["true_Z"]),float(baseline[key(r)]["flux"]),atol=1.e-13)
        np.testing.assert_allclose(float(d["true_Z"]),float(r["flux"])-float(d["WJ_mean"]),
                                   atol=1.e-13)
        if d["partition"]=="same":
            np.testing.assert_allclose(float(d["true_Z"]),float(d["fitted_Z"]),atol=1.e-13)


@pytest.mark.parametrize("method",METHODS)
def test_weak_orientation_soft_taper(method):
    # Nonzero, unsaturated correlations in both coordinate directions.
    from line_reference import align
    w = np.zeros((32,17),complex)
    w[0,6],w[-6,12] = 1.,.5j
    w[0,7],w[1,6] = .00002j,.00001
    _,taper = align(w)
    assert 0<taper<.1
    np.testing.assert_allclose(raw_bracket(w,method),independent_bracket(w,method),
                               atol=2e-15,rtol=2e-12)
