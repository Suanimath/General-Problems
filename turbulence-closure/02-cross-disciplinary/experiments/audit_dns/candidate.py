"""Independent complex representation of a proposed band extension, with no DNS inputs."""
from dataclasses import dataclass

import numpy as np

from audit import Stress, complex_velocity, crop, fwd, inv, wave


@dataclass(frozen=True)
class Parameters:
    scale: float = 1.5
    power: float = 1.5
    threshold: float = 0.25
    cutoff: float = 1.2
    gain: float = 4.


def expand(hat, m):
    h = len(hat)//2
    assert m % 2 == 0 and 2*h < m
    out = np.zeros((m, m), np.complex128)
    for a in (slice(0, h), slice(1-h, None)):
        for b in (slice(0, h), slice(1-h, None)):
            out[a,b] = hat[a,b]
    return out


def visible(grid, m):
    k = wave(grid.n)
    g = np.exp(-(k[:, None]**2+k[None, :]**2)*grid.delta**2/24)
    return expand(grid.wh/g, m), g


def hidden(w, n, config):
    """Complex packed vector A_x+iA_y, then take the Hermitian part of D* B."""
    m = len(w)
    if m < n*config.cutoff:
        raise ValueError("Candidate band crosses the temporary grid's Nyquist")
    k = wave(m)
    x, y = k[None, :], k[:, None]
    radius = np.hypot(x, y)
    radius[0, 0] = 1
    D = (1j*x-y)/radius
    d = (radius/(n/2))**config.power
    A = inv((D*d)*w, True)
    r = A.real*A.real+A.imag*A.imag
    if not r.any():
        return np.zeros_like(w)
    A *= r/(r+config.threshold*r.mean())
    t = fwd(A, True)*D.conj()
    # The inverse transform of the anti-Hermitian part contains the orthogonal component.
    i = (-np.arange(m)) % m
    t += t[np.ix_(i, i)].conj()
    z = t*(0.5*config.gain)/d
    square = np.maximum(np.abs(x), np.abs(y))/(n/2)
    z[(square < 1) | (square >= config.cutoff)] = 0
    return z


def products(grid, w, g):
    W = inv(w).real
    U = inv(complex_velocity(w), True)
    def low(a):
        return inv(g*crop(fwd(a, True), grid.n), True)
    return Stress(low(U*U) - grid.u**2, low(U*W) - grid.u*grid.w)


def trial_models(grid, config=Parameters()):
    m = int(round(grid.n*config.scale))
    w, g = visible(grid, m)
    yield "LL", products(grid, w, g)
    z = hidden(w, grid.n, config)
    yield "trial", products(grid, w+z, g)
