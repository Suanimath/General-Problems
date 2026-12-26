"""CPU regression tests, with no solver, configuration, data or GPU access."""
import numpy as np

from alias import (grid, galerkin, stress, pairs, edge_sum, edge_fft, correction,
                   edge_half, invariants)


def rank_one(psi):
    """Exact minimum-size lattice on the full square, mapped to a 1D FFT."""
    k = len(psi)//2
    g = 3*k
    n = g*(g+2)
    _, x, y = grid(k)
    idx = ((g+1)*x+y) % n
    assert np.unique(idx).size == idx.size

    def inverse(v):
        f = np.zeros(n, complex)
        f[idx] = 1j*v*psi
        return np.fft.irfft(f[:n//2+1], n, norm="forward")

    def forward(f):
        ff = np.fft.rfft(f, norm="forward")
        a = ff[np.minimum(idx, (-idx) % n)]
        return np.where(idx <= n//2, a, a.conjugate())

    u, v = inverse(x), inverse(y)
    return x*y*forward(u*u-v*v)+(y*y-x*x)*forward(u*v)


def random_psi(k):
    rng = np.random.default_rng(731)
    dim = (2*k+1, 2*k+1)
    z = rng.normal(size=dim) + 1j*rng.normal(size=dim)
    _, x, y = grid(k)
    z[k, k] = 0
    return (z+z[::-1, ::-1].conj())*.5 / np.maximum(1, x*x+y*y)


def as_half(a):
    k = len(a)//2
    m = grid(k)[0]
    out = np.zeros((3*k, 3*k//2+1), complex)
    out[m % (3*k), :k+1] = a[k:, :].T
    return out


def check(k):
    g = 3*k
    s = random_psi(k)
    m, x, y = grid(k)
    omega = (x*x+y*y)*s
    base = galerkin(s)
    inner = np.maximum(abs(x), abs(y)) < k
    corner = (abs(x) == k) & (abs(y) == k)
    maxbase = abs(base).max()
    raw = stress(s)
    error = abs(raw-base)
    print(f"K={k} max(R)={maxbase:.7g} raw residual={error.max():.7g} "
          f"corner={error[corner].max():.7g} interior={error[inner].max():.3g}")
    assert error[inner].max() < 1.e-12*maxbase and error[corner].max() > .001
    rows = {}

    def audit(name, err, scale=maxbase):
        n = abs(err).max()
        assert n < 1.e-12*scale, (name, n, scale)
        rows[name] = max(rows.get(name, 0.), n)

    audit("rank1", rank_one(s)-base)
    audit("G+1", stress(s, width=g+1)-base)
    audit("direct E,Z", invariants(s, base)/[1., k*k])
    for shift in [(0., 0.), (.1234, .1375), (-.0104, .062)]:
        a = stress(s, shift)
        c = correction(s, shift)
        audit("direct", a-c-base)
        audit("cyclic", a-correction(s, shift, edge_fft)-base)
        audit("fused", stress(s, shift, fuse_x=True)
              -correction(s, shift, edge_fft, fuse_x=True)-base)
        audit("half", as_half(c)-edge_half(as_half(omega), shift))
        audit("corrected E,Z", invariants(s, a-c)/[1., k*k])
        b = stress(s, np.array(shift)+np.pi/g)
        audit("two shifts", .5*(a+b)-base)
        # Different states at alternating phases leave a nonzero residual.
        h = 1.e-2
        alt = .5*(a+stress((1+h)*s, np.array(shift)+np.pi/g))
        alt -= .5*(1+(1+h)**2)*base
        assert abs(alt).max() > .01*error.max()*.999
        audit("time alternation identity", alt+(h+.5*h*h)*c)
        # Hermitian conjugacy is needed to reconstruct the negative edges.
        audit("real", (a-c)-(a-c)[::-1, ::-1].conj())
    print("  max abs, invariant rates scaled as (E', Z'/K^2)")
    for name, n in rows.items():
        print(f"  {name:26} {n:.4g}")

    mm = k - (k % 2 == 0)
    odd = inner | ((abs(x) == k) & (y % 2 == 1)) | ((abs(y) == k) & (x % 2 == 1))
    high = inner | (np.minimum(abs(x), abs(y)) >= (mm+1)//2)
    high &= ~corner | (k % 2 == 1)
    central = inner | (x*y >= 0)
    for mask, count in [(odd, 4*k), (high, 4*k), (central, 4*k+2)]:
        assert (mask & ~inner).sum() == count
        w = s*mask
        defect = (stress(w)-galerkin(w))*mask
        audit("mask", defect)
    # Adding the four axes preserves both instantaneous invariants but not RHS.
    axes = odd | (x*y == 0)
    w = s*axes
    c = correction(w)*axes
    assert abs(c).max() > .01
    audit("axes E,Z", invariants(w, c)/[1., k*k])
    print(f"  mask residual={rows['mask']:.4g}, axes added: C={abs(c).max():.6g}, "
          f"scaled E,Z={rows['axes E,Z']:.3g}")
    count = sum(len(list(pairs(k, t))) for t in m)
    print(f"  products/positive edge: {count}")
    if k == 32:
        assert count == 1568


def counterexamples(k=32):
    s = np.zeros((2*k+1, 2*k+1), complex)
    s[-1, k+1] = s[-1, k-2] = 1.
    s += s[::-1, ::-1].conj()
    base = galerkin(s)
    c = correction(s)
    expect = [-18*k, -54*k]
    np.testing.assert_array_equal(invariants(s, base), [0., 0.])
    np.testing.assert_array_equal(invariants(s, c), expect)
    np.testing.assert_array_equal(invariants(s.T, correction(s.T)), -np.array(expect))
    np.testing.assert_allclose(invariants(s, stress(s)), expect, rtol=2.e-12)
    print("sparse (1,1,-2), exact and aliased (E',Z')", [0, 0], expect)

    # Both corner self-folds vanish. Single-axis ones do not.
    s.fill(0.)
    s[-1, -1] = s[0, 0] = 1.
    np.testing.assert_array_equal(correction(s), 0.)
    assert abs(correction(s, edge=edge_fft)).max() < 2.e-14*k**4
    assert abs(stress(s)).max() < 2.e-14*k**4
    s[-1, k+1] = s[-1, -2] = 1.
    s[0, k-1] = s[0, 1] = 1.
    assert abs(correction(s)[0, -1]) != 0
    assert abs(stress(s)-correction(s)-galerkin(s)).max() < 2.e-14*k**4
    # Two equal corner-producing sums, opposite signs, at k=(-K,-K).
    s.fill(0.)
    s[-1, 1] = s[-1, k-1] = 1.
    s[1, -1] = s[k-1, -1] = 1.
    s += s[::-1, ::-1].conj()
    assert abs(edge_sum(s[-1, :])[0]) != 0
    assert correction(s)[0, 0] == 0
    print("double fold zero, single fold nonzero, paired corner cancellation: passed")


if __name__ == "__main__":
    for k in (5, 8, 32):
        check(k)
    counterexamples()
