"""Independent two-vector and real tensor checks for the preselected models."""
import csv
import numpy as np

from audit import Filtered, labelled
from measure import ROOT
from preselected import extension, ll, band, mixing


def freqs(n):
    return np.meshgrid(np.arange(-n//2, n//2), np.arange(-n//2, n//2))


def forward(a):
    return np.fft.fftshift(np.fft.fft2(a, norm="forward"))


def real(a):
    return np.fft.ifft2(np.fft.ifftshift(a), norm="forward").real


def direct(coarse, light=False):
    n = coarse.n
    m = (9*n//8) if light else (25*n//16)
    K = n//2
    i, j = freqs(n)
    q = i*i+j*j
    square = np.maximum(abs(i),abs(j))/K
    g = np.exp(-q*coarse.delta**2/24)
    if light:
        g /= np.sqrt(1+np.minimum(1,q/K**2)/8)
    wh = np.fft.fftshift(coarse.wh)
    w = wh/g
    u = 1j*j*wh/np.maximum(1,q)
    v = -1j*i*wh/np.maximum(1,q)
    ux, uy, vx = 1j*i*u, 1j*j*u, 1j*i*v
    sl = slice((m-n)//2, (m+n)//2)
    def large(z):
        return np.pad(z, (m-n)//2)
    def small(f):
        res = forward(f)[sl,sl].copy()
        res[0] = res[:,0] = 0
        return res

    x, y = freqs(m)
    Q = x*x+y*y
    kabs = np.sqrt(np.maximum(Q,1))
    rx, ry = 1j*x/kabs, 1j*y/kabs
    s = (kabs/K)**1.5
    W = large(w)
    zw = np.zeros_like(W)
    if not light:
        ax, ay = real(rx*s*W), real(ry*s*W)
        r = ax**2 + ay**2
        a = r.mean()/(16*r+r.mean())
        zw = 1.5/np.mean(a**2)/s*(rx*forward(ax*a)+ry*forward(ay*a))
        mask = np.maximum(abs(x),abs(y))
        zw[(mask<K) | (mask>=17*K/16)] = 0

    def terms(field):
        phi = field/np.maximum(Q, 1)
        a, b, z = real(1j*y*phi), real(-1j*x*phi), real(field)
        return np.array([small(ai) for ai in (a*a, a*b, b*b, a*z, b*z)])

    F = terms(W+zw)
    damp = 0.
    if not light:
        e = np.abs(w)**2/np.maximum(1,q)
        b6 = e[(square>=.75)&(square<.875)].sum()
        b7 = e[(square>=.875)&(square<1)].sum()
        M = np.sum(e*(q/K**2)**2.5)
        mu = np.clip(1.75*b7**2/(max(b6-b7, M/64)*M),0,.75) if M else 0.
        F += mu*terms(W*(np.sqrt(Q)/K)**2.5)
        R = -1j*(i*F[3] + j*F[4])
        E, Z = np.vdot(w/np.maximum(1,q), R).real, np.vdot(w,R).real
        A, B = np.sum(square**4*abs(w)**2), np.sum(q*square**4*abs(w)**2)
        nu = max(0, Z/B, (4*K**2*E-Z)/(4*K**2*A-B))
        damp = nu*square**4

    T11 = real(g*F[0]-2*damp*ux)-real(u)**2
    T12 = real(g*F[1]-damp*(uy+vx))-real(u)*real(v)
    T22 = real(g*F[2]+2*damp*ux)-real(v)**2
    hx = real(g*F[3]-1j*i*damp*wh)-real(u)*real(wh)
    hy = real(g*F[4]-1j*j*damp*wh)-real(v)*real(wh)
    return T11-T22+2j*T12, hx+1j*hy, np.fft.ifftshift(zw)


def test_direct_preselected():
    raw = np.random.default_rng(1).normal(size=(128,128))
    u, _ = labelled(raw, 64)
    for light in (True, False):
        t, h, z = direct(u, light)
        actual = ll(u, light=True) if light else band(u)
        np.testing.assert_allclose(actual.T, t, atol=2e-14)
        np.testing.assert_allclose(actual.Z, h, atol=2e-14)
        if not light:
            x, y = freqs(64)
            w = np.fft.fftshift(u.wh)*np.exp((x*x+y*y)*u.delta**2/24)
            packed, _ = extension(np.fft.ifftshift(np.pad(w, 18)),32)
            np.testing.assert_allclose(packed, z, atol=1e-14)


def test_corrected_damping_balances():
    omega = np.random.default_rng(23).normal(size=(128,128))
    u, _ = labelled(omega, 64)
    info = {}
    tau = band(u, info)
    x, y = freqs(64)
    q = x*x+y*y
    g = np.exp(-q*u.delta**2/24)
    w = np.fft.fftshift(u.wh)/g
    h = tau.Z+u.u*u.w
    R = -1j*(x*forward(h.real)+y*forward(h.imag))/g
    E, Z = np.vdot(w/np.maximum(1,q),R).real, np.vdot(w,R).real
    assert np.isclose(E, info["E_after"], atol=2e-15)
    assert np.isclose(Z, info["Z_after"], atol=2e-14)
    assert Z <= 1.e-13 and 64**2*E-Z <= 1.e-12


def test_constant_and_zero_field():
    for dc in [0., 2.]:
        w = np.zeros((32,32), np.complex128)
        w[0,0] = dc
        input_grid = Filtered(w)
        detail = {}
        with np.errstate(all="raise"):
            for t in [band(input_grid, detail), ll(input_grid, True)]:
                assert not t.T.any() and not t.Z.any()
        assert all(value==0 for value in detail.values())


def test_mixing_branches():
    assert mixing(1.,0.,1.) == 0.
    assert mixing(1.,1.,0.) == 0.
    assert mixing(1.,2.,1.) == .75
    assert mixing(1.,1.,1.) == .75
    assert mixing(1.,.99,1.) == .75
    assert mixing(1.,.5,4.) == .21875


def test_precheck_diagnostics():
    for case in [1,3]:
        with (ROOT/"data"/"precheck"/f"Case{case}-train-coefficients.csv").open() as source:
            rows = list(csv.DictReader(source))
        assert len(rows) == 2
        for row in rows:
            assert float(row["Z_after"]) <= 1e-12
            assert float(row["cone_after"]) <= 1e-12
            assert 0 <= float(row["mu"]) <= .75
            assert 0 <= float(row["nu"])


def test_main_padded_rhs_tensor_and_vector_agree():
    omega = np.random.default_rng(11).normal(size=(128,128))
    grid, _ = labelled(omega, 64)
    x, y = freqs(grid.n)
    for model in [band(grid), ll(grid)]:
        pair = model.Z + grid.u*grid.w
        tensor = model.T + grid.u**2
        by_vector = -1j*(x*forward(pair.real)+y*forward(pair.imag))
        by_tensor = .5*(x*x-y*y)*forward(tensor.imag) - x*y*forward(tensor.real)
        np.testing.assert_allclose(by_vector, by_tensor, atol=5e-14)


def test_continuous_outer_energy_floor():
    M, small = 10., 1.e-6
    assert mixing(0.,0.,0.) == 0.
    assert np.isclose(mixing(0.,small,M), 112*(small/M)**2, rtol=1.e-13, atol=0)
    assert np.isclose(mixing(.1,.1,M), mixing(.1+M/64,.1,M), rtol=1.e-13)
    assert abs(mixing(.1+M/64+1e-10,.1,M)-mixing(.1,.1,M)) < 1.e-10


def test_periodic_patch_adjoint_and_checkerboard():
    from preselected import patch_diff, patch_adjoint, patch_extension
    rng = np.random.default_rng(12)
    v, f, g = rng.normal(size=(3,70,70))
    p, r = patch_diff(v)
    assert np.isclose(np.vdot(f,p)+np.vdot(g,r), np.vdot(patch_adjoint(f,g),v),
                      atol=1.e-12)
    checkerboard = (-1.)**np.indices((70,70)).sum(axis=0)
    for a in (np.ones_like(v), checkerboard):
        assert all(not diff.any() for diff in patch_diff(a))
    for zero in [(0,0), (35,35)]:
        w = np.zeros(v.shape, dtype=np.complex128)
        w[zero] = 1.
        with np.errstate(all="raise"):
            z, aa = patch_extension(w,32)
        assert aa == 0 and not z.any()


def test_patch_by_spectral_symbols():
    from preselected import patch_extension
    omega = np.random.default_rng(37).normal(size=(128,128))
    coarse, _ = labelled(omega, 64)
    n, K = 64, 32
    i, j = freqs(n)
    g = np.exp(-(i*i+j*j)*coarse.delta**2/24)
    gc = g/np.sqrt(1+np.minimum(1,(i*i+j*j)/K**2)/8)
    for m in (70,72):
        x,y = freqs(m)
        u,v = np.exp(-2j*np.pi*x/m), np.exp(-2j*np.pi*y/m)
        l1,l2 = (u*v-1)/np.sqrt(2), (v-u)/np.sqrt(2)
        J = np.sqrt(np.abs(l1)**2+np.abs(l2)**2)
        J[J<1.e-14] = np.inf
        d = (np.hypot(x,y)/K)**1.5
        pad = (m-n)//2
        w = np.pad(np.fft.fftshift(coarse.wh)/g,pad)
        dx,dy = real(l1*(d/J)*w), real(l2*(d/J)*w)
        r = dx**2+dy**2
        a = 1/(1+16*r/r.mean())
        z = np.zeros_like(w)
        region = (np.maximum(abs(x),abs(y))>=K) & (np.maximum(abs(x),abs(y))<17*K/16)
        div = l1.conj()*forward(a*dx)+l2.conj()*forward(a*dy)
        z[region] = -1.25/np.mean(a*a)*div[region]/(d[region]*J[region])
        actual, aa = patch_extension(np.fft.ifftshift(w), K)
        np.testing.assert_allclose(np.fft.fftshift(actual), z, atol=2.e-15)
        assert np.isclose(aa, np.mean(a*a))
        W = np.pad(np.fft.fftshift(coarse.wh)/gc,pad)+z
        p = W/np.maximum(1,x*x+y*y)
        u_f,v_f = real(1j*y*p),real(-1j*x*p)
        def filt(t):
            small = forward(t)[pad:-pad,pad:-pad].copy()
            small[0,:] = small[:,0] = 0
            return real(gc*small)
        real_stress = filt(u_f**2-v_f**2)+2j*filt(u_f*v_f)-coarse.u**2
        real_flux = filt(u_f*real(W))+1j*filt(v_f*real(W))-coarse.u*coarse.w
        point = ll(coarse, True, m/n, True)
        np.testing.assert_allclose(point.T, real_stress, atol=2e-14)
        np.testing.assert_allclose(point.Z, real_flux, atol=2e-14)


def test_quick_variants_null_field():
    from preselected import models
    blank = Filtered(np.zeros((64,64), np.complex128))
    with np.errstate(all="raise"):
        for name, stress in models(blank):
            assert not stress.T.any() and not stress.Z.any(), name
