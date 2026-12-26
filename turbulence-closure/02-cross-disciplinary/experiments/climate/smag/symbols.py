"""Host Fourier operators. This module is NumPy-only and needs no CUDA."""
import numpy as np

# Section 5.1 of van Gastelen et al., Computers & Fluids 311 (2026) 107028.
CS = {32: .23, 64: .22, 128: .18}
METHODS = {"smag": 1}     # code 1 uses filtered input, forcing and output


def work(model,n):
    """Per member per full step, in real 3N/2 transforms."""
    if model not in METHODS or n not in CS:
        raise ValueError("no published coefficient for this model or resolution")
    return 45.  # five stages, each with seven C2R and two R2C transforms


def multipliers(n):
    m = 3*n//2
    x = np.fft.rfftfreq(m,d=1/m)[None,:]
    y = np.fft.fftfreq(m,d=1/m)[:,None]
    q = x*x+y*y
    iq = np.divide(1.,q,out=np.zeros_like(q),where=q>0)
    # u, v, Sxx, Sxy, omega, omega_x, omega_y. Axes [y,x].
    return np.ascontiguousarray(np.stack(np.broadcast_arrays(
        1j*y*iq, -1j*x*iq, -x*y*iq, .5*(x*x-y*y)*iq, np.ones_like(q),
        1j*x, 1j*y)), dtype=np.complex128)
