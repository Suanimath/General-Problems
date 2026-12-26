"""Independent CPU check of the closed spectral square on G=3K.

All arrays are normalized Fourier coefficients. Full arrays use [x,y] in
-K..K order. Only edge_half uses R2C input in [y mod G,x>=0] order.
The returned nonlinear term is -u.grad(omega), u=(psi_y,-psi_x).
"""
from __future__ import annotations
import numpy as np


def grid(k):
    m = np.arange(-k, k + 1)
    return m, m[:, None], m[None, :]


def galerkin(psi):
    """Direct, ordered, nonperiodized -u.grad(omega), no stress identity."""
    k = len(psi) // 2
    n = len(psi)
    m, x, y = grid(k)
    omega = (x*x + y*y)*psi
    out = np.zeros_like(psi)
    for px in m:
        a = slice(max(-px, 0), min(n, n-px))
        b = slice(max(px, 0), min(n, n+px))
        for py in m:
            s = psi[px+k, py+k]
            if s == 0:
                continue
            c = slice(max(-py, 0), min(n, n-py))
            d = slice(max(py, 0), min(n, n+py))
            out[b, d] += s * (py*x[a, :] - px*y[:, c]) * omega[a, c]
    return out


def stress(psi, shift=(0., 0.), *, fuse_x=False, width=None):
    """Separable FFT implementation with optional exposed x-edge correction."""
    k = len(psi) // 2
    g = 3*k if width is None else width
    m, x, y = grid(k)
    select = np.ix_(m % g, m % g)
    phase = np.exp(1j*(x*shift[0] + y*shift[1]))

    def inverse(v):
        arr = np.zeros((g, g), complex)
        arr[select] = 1j*v*psi*phase
        strip = np.fft.ifft(arr, axis=1, norm="forward")
        field = np.fft.ifft(strip, axis=0, norm="forward")
        return strip, field.real

    sx, u = inverse(x)
    sy, v = inverse(y)
    a = np.fft.fft(u*u - v*v, axis=0, norm="forward")
    b = np.fft.fft(u*v, axis=0, norm="forward")
    if fuse_x:
        assert g == 3*k
        for i in [k, -k]:
            a[-i] -= sx[i]**2 - sy[i]**2
            b[-i] -= sx[i]*sy[i]
    a = np.fft.fft(a, axis=1, norm="forward")[select]
    b = np.fft.fft(b, axis=1, norm="forward")[select]
    return (x*y*a + (y*y-x*x)*b) * phase.conjugate()


def pairs(k, t):
    """Unordered j<=l with j+l=t. Skip the exactly vanishing output t=0."""
    if t:
        for j in range(max(-k, t-k), t//2+1):
            ell = t-j
            weight = 3*k*k-t*t - 2*j*ell
            yield j, ell, weight * (0.5 if j == ell else 1.)


def edge_sum(f):
    """Positive normal +K as source, target (-K,t); negate after x/y swap."""
    k = len(f)//2
    out = np.zeros_like(f)
    for t in range(-k, k+1):
        out[k+t] = k*t*sum(w*f[k+j]*f[k+ell] for j, ell, w in pairs(k, t))
    return out


def edge_fft(f):
    """Two length-3K cyclic squares, 4 complex 1D transforms per edge."""
    k = len(f)//2
    t = grid(k)[0]
    g = 3*k

    def square(values):
        v = np.zeros(g, complex)
        v[t % g] = values
        s = np.fft.ifft(v, norm="forward")
        return np.fft.fft(s*s, norm="forward")[t % g]

    return k*t*(0.5*(3*k*k-t*t)*square(f)-square(t*f))


def correction(psi, shift=(0., 0.), edge=edge_sum, *, fuse_x=False):
    """Folded stress to subtract. Corners accumulate both directions."""
    k = len(psi)//2
    out = np.zeros_like(psi)
    if not fuse_x:
        cx = np.exp(3j*k*shift[0])*edge(psi[-1, :])
        out[0, :] += cx
        out[-1, :] += cx[::-1].conj()
    cy = -np.exp(3j*k*shift[1])*edge(psi[:, -1])
    out[:, 0] += cy
    out[:, -1] += cy[::-1].conj()
    return out


def edge_half(omega, shift=(0., 0.)):
    """R2C input [y mod G, nonnegative x] incl. corner frequencies at K."""
    g = len(omega)
    k = g//3
    t = np.arange(-k, k+1)
    assert g == 3*k and omega.shape == (g, g//2+1)
    fx = omega[t % g, k] / (k*k+t*t)
    fy = np.where(t >= 0, omega[k, abs(t)], omega[-k, abs(t)].conj()) / (k*k+t*t)
    cx = np.exp(1j*g*shift[0])*edge_sum(fx)
    cy = -np.exp(1j*g*shift[1])*edge_sum(fy)
    out = np.zeros_like(omega)
    out[t % g, k] += cx[::-1].conj()
    out[-k, 1:k+1] += cy[k+1:]
    out[k, 1:k+1] += cy[k-1::-1].conj()
    return out


def invariants(psi, rhs):
    """Instantaneous energy/enstrophy rates, not finite-step drifts."""
    _, x, y = grid(len(psi)//2)
    z = (psi.conj()*rhs).real
    return np.array([z.sum(), ((x*x+y*y)*z).sum()])
