"""A spare half-spectrum line for exact closed-square Galerkin products.

x is the real-transform axis. Input and output use series coefficients,
[..., y=-K..K, x=0..K].  Leading dimensions are independent samples.
Only the four displayed axis passes execute FFTs.
"""
import numpy as np


def stress(z):
    x, y = z
    return np.stack((x*x-y*y, x*y))


def euler(psi, *, raw=False, fft=np.fft, corrected=True):
    """Return (-u.grad(omega), [X²-Y², XY]). raw=True mimics unnormalized GPU FFTs."""
    a = np.asarray(psi, dtype=np.complex128)
    k = a.shape[-1]-1
    if k < 3 or a.shape[-2:] != (2*k+1, k+1):
        raise ValueError("expected compact half-spectrum with K >= 3")
    if not np.isfinite(a).all() or not np.allclose(a[..., :, 0], a[..., ::-1, 0].conj(),
                                                  rtol=1.e-13, atol=1.e-14):
        raise ValueError("invalid real field")
    g, h = 3*k, k+1
    t, j = np.arange(k+1), np.arange(-k,k+1)
    x, y = t[None,:], j[:,None]
    z = np.stack((1j*x*a,1j*y*a))
    buf = np.zeros((*z.shape[:-2],g,g//2+1), dtype=z.dtype)
    buf[...,j%g,:k+1] = z
    if corrected:
        # j<0 on y=+K uses the conjugate of (-j,-K).
        buf[...,j%g,h] = np.concatenate((z[...,0,:0:-1].conj(),z[...,-1,:]),axis=-1)

    mixed = fft.ifft(buf,axis=-2,norm="forward")
    if corrected:
        vertical = stress(mixed[...,k]).conj()
        horizontal = stress(mixed[...,h])
        mixed[...,h] = 0.
    real = fft.irfft(mixed,n=g,axis=-1,norm="forward")

    mode = "backward" if raw else "forward"
    gain = g if raw else 1
    mixed = fft.rfft(stress(real),axis=-1,norm=mode)
    if corrected:
        mixed[...,k] -= gain*vertical
        mixed[...,h] = gain*horizontal
    transformed = fft.fft(mixed,axis=-2,norm=mode)
    ab = transformed[...,j%g,:k+1].copy()
    if corrected:
        ab[...,0,:] -= transformed[...,t,h]
        ab[...,-1,:] -= transformed[...,(-t)%g,h].conj()
    if raw:
        ab /= g*g
    if corrected:
        # Both single-axis removals included the same double wrap at a corner.
        # Needed for individual stresses. Their Euler projection kills this term.
        ab[...,[0,-1],k] += stress(z[...,[0,-1],k].conj())
    return x*y*ab[0]+(y*y-x*x)*ab[1], ab
