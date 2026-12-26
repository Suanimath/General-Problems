"""Cross-check the complex representation with a real, shifted FFT tensor construction."""
import itertools
import math
import numpy as np
import pytest

from audit import crop, fwd, gradient_models, inv, labelled, score, wave


def real_reference(omega, n):
    N = len(omega)
    delta = 4*np.pi/n
    dns = np.fft.fft2(omega)
    k = np.arange(-N//2, N//2)
    ky, kx = np.meshgrid(k, k, indexing="ij")
    q = kx*kx + ky*ky
    ph = np.fft.fftshift(dns)/np.where(q > 0, q, np.inf)
    def physical(shifted):
        return np.fft.ifft2(np.fft.ifftshift(shifted)).real
    def filter_field(a):
        g = np.exp(-q*delta**2/24)
        gaussian = np.fft.fftshift(np.fft.fft2(a))*g
        p = (N-n)//2
        win = gaussian[p:p+n, p:p+n].copy()
        win[0, :] = win[:, 0] = 0
        return physical(win)*(n/N)**2
    dns_fields = [physical(1j*ky*ph), physical(-1j*kx*ph), omega]
    fields = list(map(filter_field, dns_fields))
    t = np.array([[filter_field(dns_fields[i]*dns_fields[j])-fields[i]*fields[j]
                   for j in range(3)] for i in range(2)])
    k = np.arange(-n//2, n//2)
    kx, ky = np.meshgrid(k, k)
    def deriv(a, directions):
        w = np.fft.fftshift(np.fft.fft2(a))
        for d in directions:
            w *= 1j*(kx if d == 0 else ky)
        return physical(w)
    g = np.array([[deriv(x, [d]) for x in fields] for d in (0, 1)])
    def contract(tensor):
        return -(tensor[:, :2]*g[:, :2]).sum((0, 1)), -(tensor[:, 2]*g[:, 2]).sum(0)
    yield contract(t)
    m = np.zeros_like(t)
    for degree in range(1, 4):
        coef = (delta**2/12)**degree/math.factorial(degree)
        for seq in itertools.product([0, 1], repeat=degree):
            v = np.array([deriv(x, seq) for x in fields])
            m += coef*v[:2, None]*v[None, :]
        yield contract(m)


@pytest.mark.parametrize("n", [16, 32])
def test_real_tensor_check(n):
    w = np.random.default_rng(95).standard_normal((64, 64))
    resolved, truth = labelled(w, n)
    models = [truth]+[s for _, s in gradient_models(resolved)]
    for stress, reference in zip(models, real_reference(w, n), strict=True):
        p, z, _ = resolved.powers(stress)
        np.testing.assert_allclose(p, reference[0], atol=2e-14, rtol=2e-12)
        np.testing.assert_allclose(z, reference[1], atol=2e-13, rtol=2e-12)


def test_square_filter():
    x, y = np.meshgrid(np.arange(64)*2*np.pi/64, np.arange(64)*2*np.pi/64)
    field = np.cos(7*x+7*y) + np.sin(8*x) + np.cos(9*y)
    coarse, _ = labelled(field, 16)
    np.testing.assert_allclose(coarse.w, np.cos(7*x+7*y)[::4, ::4]*
                               np.exp(-98*(4*np.pi/16)**2/24), atol=4e-15)
    assert not np.any(coarse.wh[8, :]) and not np.any(coarse.wh[:, 8])


def test_equivariance_and_pointwise_energy():
    w = np.random.default_rng(29).standard_normal((64, 64))
    u, truth = labelled(w, 16)
    shifted, ts = labelled(np.roll(w, (4, 12), axis=(0, 1)), 16)
    for a, b in zip([truth] + [s for _,s in gradient_models(u)],
                    [ts] + [s for _,s in gradient_models(shifted)], strict=True):
        p = u.powers(a)[0]
        np.testing.assert_allclose(np.roll(p, (1, 3), axis=(0, 1)),
                                   shifted.powers(b)[0], atol=1e-14)
    k = wave(u.n)
    ux = inv((1j*k[None, :])*u.uh)
    uy = inv((1j*k[:, None])*u.uh)
    np.testing.assert_allclose(ux.real+uy.imag, 0, atol=1e-14)
    np.testing.assert_allclose(ux.imag-uy.real, u.w-u.w.mean(), atol=1e-14)
    rows = list(score(u, truth))
    assert rows[0]["ratio_P"] == 1 and np.isnan(rows[1]["cc_P"])
    assert abs(rows[1]["P"]) < 1e-15


def test_no_alias_enstrophy_equivalence():
    k = np.arange(64)*2*np.pi/64
    x, y = np.meshgrid(k, k)
    w = np.sin(x) + 2*np.cos(2*y) + np.sin(x+2*y)
    grid, truth = labelled(w, 32)
    for model in [truth] + [s for _,s in gradient_models(grid)]:
        _, z, curl = grid.powers(model)
        assert abs(z.mean()-curl.mean()) < 2e-15


def test_complex_candidate_matches_two_real_channels():
    from candidate import Parameters, hidden, visible, trial_models
    cfg = Parameters()
    src = np.random.default_rng(51).standard_normal((64, 64))
    coarse, _ = labelled(src, 16)
    m = 24
    w, g = visible(coarse, m)
    z = hidden(w, 16, cfg)
    x, y = np.meshgrid(np.fft.fftfreq(m, d=1/m), np.fft.fftfreq(m, d=1/m))
    radius = np.hypot(x, y)
    radius[0, 0] = 1
    dx, dy = 1j*x/radius, 1j*y/radius
    d = (radius/8)**cfg.power
    a = np.fft.ifft2(dx*d*w, norm="forward").real
    b = np.fft.ifft2(dy*d*w, norm="forward").real
    r = a*a+b*b
    shrink = r/(r+cfg.threshold*r.mean())
    ax = np.fft.fft2(a*shrink, norm="forward")
    by = np.fft.fft2(b*shrink, norm="forward")
    expected = cfg.gain*(dx.conj()*ax + dy.conj()*by)/d
    band = np.maximum(abs(x), abs(y))/8
    expected[(band<1) | (band>=cfg.cutoff)] = 0
    np.testing.assert_allclose(z, expected, atol=1e-14, rtol=1e-12)
    assert np.max(abs(inv(z).imag)) < 1e-14
    for (_, stress), high in zip(trial_models(coarse), (0, z), strict=True):
        raw = inv(w+high).real
        refP, refZ = next(real_reference(raw, 16))
        p, z_power, _ = coarse.powers(stress)
        np.testing.assert_allclose(p, refP, atol=1e-14)
        np.testing.assert_allclose(z_power, refZ, atol=1e-13)


def test_LL_alias_threshold():
    from candidate import visible, products
    src = np.random.default_rng(64).standard_normal((64, 64))
    coarse, _ = labelled(src, 16)
    def product(m):
        return products(coarse, *visible(coarse, m)).T
    np.testing.assert_allclose(product(24), product(36), atol=1e-15)
    assert np.max(abs(product(20)-product(36))) > 1e-12


def test_same_snapshot_is_not_counted_as_a_second_sample():
    import csv
    from measure import ROOT
    def rows(name):
        with (ROOT/"data"/name).open() as source:
            return list(csv.DictReader(source))
    k1 = rows("K1.csv")[0]
    training = [row for row in rows("Case1-train.csv") if row["model"]=="FDNS"]
    assert [row["frame"] for row in training if row["frame_sha256"] == k1["frame_sha256"]] == ["4"]
    assert len(set(row["frame_sha256"] for row in training)) == 5
