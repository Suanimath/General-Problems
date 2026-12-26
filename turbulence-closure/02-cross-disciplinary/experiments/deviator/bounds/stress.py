"""Two forward transforms for the full, dealiased vorticity RHS.

The inverse transforms return real arrays. Each nonzero spin uses two real
arrays, ordered by the real and imaginary parts of its *polynomial* symbol.
"""
import numpy as np

CHANNELS = (2, 3, 6, 8)


def features(n, m, d, cells=2., half=True):
    """Fourier multipliers for normalized vorticity. Axes are [ky,kx]."""
    if (not isinstance(d,(int,np.integer)) or isinstance(d,(bool,np.bool_))
            or n % 2 or not (0 <= d <= 3 and n >= 6 and m >= n and 0 < cells < np.inf)):
        raise ValueError("invalid grid, degree or filter width")
    signed = np.rint(np.fft.fftfreq(m)*m).astype(float)
    p = (np.arange(m//2+1) if half else signed)[None, :] + 1j*signed[:, None]
    s = (2*np.pi*cells/n)**2/24
    q = p.real**2+p.imag**2
    x = s*q
    psi = np.divide(1., q, out=np.zeros_like(q), where=q != 0)
    if d == 0:
        rows = (1j*p.real, 1j*p.imag)
    elif d == 1:
        rows = (1+2*x, (p**2).real, (p**2).imag)
    elif d == 2:
        h = s*p**3
        rows = (1j*p.real, 1j*p.imag, 1j*p.real*x, 1j*p.imag*x, 1j*h.real, 1j*h.imag)
    else:
        h = p**2
        t = s**2*h**2
        rows = (1+2*x+x**2/2, x+x**2, h.real, h.imag, x*h.real, x*h.imag,
                t.real, t.imag)
    return np.ascontiguousarray(psi*np.stack(rows), dtype=np.complex128)


def quadratics(rows):
    """Single physical-space contraction. Return Re(Q), Im(Q)/2 for C_k."""
    d = CHANNELS.index(len(rows))
    def spin(i):
        return rows[i]+1j*rows[i+1]
    if d == 0:
        q = spin(0)**2
    elif d == 1:
        q = rows[0]*spin(1)
    elif d == 2:
        x, y, h = spin(0), spin(2), spin(4)
        q = x*x + y*(x+y) + h*(x+y).conj()
    else:
        a, b = rows[:2]
        y, z, h = spin(2), spin(4), spin(6)
        q = a*y + b*z + h*(y/2+z/3).conj()
    return np.stack((q.real, .5*q.imag))


def calculate(w, d, cells=2.):
    """Both signs of n/2 are separate. Return a complex128 spectrum."""
    w = np.asarray(w,dtype=np.complex128)
    if w.ndim != 2 or w.shape[0] != w.shape[1] or len(w)<7 or not len(w)%2:
        raise ValueError("expected a square spectrum with even base grid n >= 6")
    n = len(w)-1
    k = n//2
    m = 3*k
    ii = np.arange(-k, k+1)
    both = np.ix_(ii, ii)
    if w[0, 0] or not np.isfinite(w).all() or not np.allclose(
            w[both], w[both][::-1, ::-1].conj(), rtol=1.e-14, atol=1.e-14):
        raise ValueError("real zero-mean vorticity required")
    half = np.zeros((m, m//2+1), complex)
    half[ii, :k+1] = w[ii, :k+1]
    u = np.fft.irfft2(half*features(n, m, d, cells), s=(m, m), norm="forward")
    a, b = np.fft.rfft2(quadratics(u), norm="forward")
    y = ii[1:-1, None]
    x = np.arange(k)[None, :]
    out = np.zeros_like(w)
    out[y, x] = (x*y)*a[y, x]+(y*y-x*x)*b[y, x]
    out[y, -x[:, 1:]] = out[-y, x[:, 1:]].conj()
    return out
