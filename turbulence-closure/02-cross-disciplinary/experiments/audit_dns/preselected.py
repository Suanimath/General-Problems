"""Independent implementation of the preselected full and light closures.

All transforms use normalized Fourier coefficients. The low solution is the only input.
"""
import numpy as np

from audit import Stress, complex_velocity, crop, fwd, inv
from candidate import expand, products


def symbols(n, K):
    k = np.arange(n, dtype=np.float64)
    k[n//2:] -= n
    kx, ky = k[None,:], k[:,None]
    return (kx*kx+ky*ky, np.maximum(np.abs(kx), np.abs(ky))/K, kx, ky)


def hermitian(v):
    i = (-np.arange(len(v))) % len(v)
    return (v + v[np.ix_(i, i)].conj())*0.5


def extension(w, K):
    """Packed Riesz transform, the sign of the final contraction is +i k / |k|."""
    q, square, x, y = symbols(len(w), K)
    d = (q/(K*K))**0.75
    q[0, 0] = 1
    riesz = (1j*x-y)/np.sqrt(q)
    A = inv(riesz*d*w, True)
    r = A.real*A.real+A.imag*A.imag
    offset = r.mean()/16
    if not offset:
        return np.zeros_like(w), 0.
    a = offset/(r+offset)
    second = np.mean(a*a)
    A *= a
    t = hermitian(-riesz.conj()*fwd(A, True))
    d[0, 0] = 1
    t *= (1.5/second)/d
    t[(square < 1) | (square >= 17/16)] = 0
    return t, second


def mixing(b6, b7, M):
    """Continuous floor for the difference of adjacent outer energy bands."""
    if M <= 0:
        return 0.
    return min(.75, 1.75*(b7/M)**2/max((b6-b7)/M, 1/64))


def total_products(w, n):
    U = inv(complex_velocity(w), True)
    W = inv(w).real
    return crop(fwd(U*U, True), n), crop(fwd(U*W, True), n)


def correct(w, q, square, velocity_vorticity, K):
    """Compute the damping coefficient from the unfiltered, total flux on the visible grid."""
    _, _, x, y = symbols(len(w), K)
    # For h=h_x+i h_y the Hermitian part of (-i k_x-k_y) h is -i k·(h_x,h_y).
    rhs = hermitian((-1j*x-y)*velocity_vorticity)
    power = (w.conj()*rhs).real
    E = np.sum(power/np.maximum(q, 1))
    Z = np.sum(power)
    rho = square**4
    damp = rho*np.abs(w)**2
    A0, B0 = np.sum(damp), np.sum(q*damp)
    L = 4*K*K
    nu = max(0., Z/B0, (L*E-Z)/(L*A0-B0)) if B0 else 0.
    return rho*nu, dict(E=E, Z=Z, A0=A0, B0=B0, nu=nu,
                        E_after=E-nu*A0, Z_after=Z-nu*B0,
                        cone_after=L*E-Z-nu*(L*A0-B0))


def band(grid, details=None):
    n = grid.n
    K, m = n//2, 25*n//16
    if 25*n % 32:
        raise ValueError("Expected an even temporary side length 25N/16")
    q, square, _, _ = symbols(n, K)
    g = np.exp(-q*grid.delta**2/24)
    w = grid.wh/g
    e = np.abs(w)**2/np.maximum(q, 1)
    e[0, 0] = 0
    b6 = e[(square >= 6/8) & (square < 7/8)].sum()
    b7 = e[(square >= 7/8) & (square < 1)].sum()
    M = np.sum(e*(q/(K*K))**2.5)
    mu = mixing(b6, b7, M)
    first = expand(w, m)
    z, aa = extension(first, K)
    if details is not None:
        details.update(b6=b6, b7=b7, M=M, mu=mu, mean_a2=aa, z_norm=np.linalg.norm(z))
    first += z
    del z
    T, H = total_products(first, n)
    del first
    if mu:
        second = expand(w*(q/(K*K))**1.25, m)
        Tv, Hv = total_products(second, n)
        T += mu*Tv
        H += mu*Hv
        del second, Tv, Hv
    damping, diagnostics = correct(w, q, square, H, K)
    if details is not None:
        details.update(diagnostics)
    # Traceless encoding of strain is (d_x+i d_y)U, so T correction has a factor 2.
    T *= g
    H *= g
    T -= 2*damping*grid.ik*grid.uh
    H -= damping*grid.ik*grid.wh
    return Stress(inv(T, True)-grid.u**2, inv(H, True)-grid.u*grid.w)


def patch_diff(u):
    """Periodic difference on [y,x], with both outputs anchored at the same cell."""
    return ((np.roll(u, (1,1), (0,1))-u)/np.sqrt(2),
            (np.roll(u,1,0)-np.roll(u,1,1))/np.sqrt(2))


def patch_adjoint(v, w):
    return (np.roll(v, (-1,-1), (0,1))-v + np.roll(w,-1,0)-np.roll(w,-1,1))/np.sqrt(2)


def patch_extension(w, K):
    """Use the original Gaussian deconvolution as input to the high-mode predictor."""
    m = len(w)
    q, square, x, y = symbols(m, K)
    j = np.sqrt(2*(1-np.cos(2*np.pi*x/m)*np.cos(2*np.pi*y/m)))
    j[0,0] = j[m//2,m//2] = 0
    d = (q/(K*K))**.75
    slope = np.divide(d, j, out=np.zeros_like(d), where=j>0)
    first, second = patch_diff(inv(w*slope, True).real)
    r = first**2 + second**2
    offset = r.mean()/16
    if not offset:
        return np.zeros_like(w), 0.
    a = offset/(r+offset)
    avg = np.mean(a*a)
    raw = fwd(patch_adjoint(a*first, a*second), True)
    z = np.zeros_like(raw)
    pick = (square>=1) & (square<17/16) & (j>0)
    z[pick] = (-1.25/avg)*raw[pick]/(d[pick]*j[pick])
    return z, avg


def ll(grid, light=False, pad=None, patch=False, details=None):
    """LL, compact, and compact plus the patch correction on a prescribed product grid."""
    n = grid.n
    q, _, _, _ = symbols(n, n//2)
    g = np.exp(-q*grid.delta**2/24)
    if pad is None:
        pad = 9/8 if light else 3/2
    m = int(n*pad)
    if m != n*pad or m % 2 or m < (17/16)*n:
        raise ValueError("Product grid must be even and contain the assumed band")
    response = g/np.sqrt(1+.125*np.minimum(1, q/(n//2)**2)) if light else g
    w = expand(grid.wh/response, m)
    if patch:
        z, aa = patch_extension(expand(grid.wh/g, m), n//2)
        w += z
        if details is not None:
            details.update(mean_a2=aa, z_norm=np.linalg.norm(z))
    return products(grid, w, response)


def models(grid, details=None):
    yield "LL", ll(grid)
    for name, pad, patch in (("compact", 9/8, False), ("compact10", 5/4, False),
                            ("tight", 35/32, False), ("patch", 35/32, True),
                            ("patch9", 9/8, True)):
        aux = {} if details is not None else None
        yield name, ll(grid, True, pad, patch, aux)
        if aux:
            details.update({f"{name}_{key}": value for key, value in aux.items()})
    yield "band", band(grid, details)
