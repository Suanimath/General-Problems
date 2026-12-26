"""CPU algebra for 2-pi periodic vorticity. No datasets or solver dependencies.

Arrays are full, normalized, conjugate-symmetric Fourier coefficients [x,y],
each axis in 1-K,...,K-1 order. Zero mean is required. On R2C layouts,
all reductions need Hermitian multiplicities.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Square:
    K: int = 32
    kf: int = 4
    alpha: float = .1
    nu: float = .001

    def __post_init__(self):
        if not (0 < 2*self.kf < self.K and self.alpha >= 0 and self.nu > 0):
            raise ValueError("Need 0 < 2 kf < K and positive viscosity.")

    @property
    def f(self):
        return self.kf**2

    @property
    def axes(self):
        m = np.arange(1-self.K, self.K)
        return m[:, None], m[None, :]

    @property
    def q(self):
        x, y = self.axes
        return x*x+y*y

    @property
    def qi(self):
        q = self.q
        return np.divide(1., q, where=q > 0, out=np.zeros(q.shape))

    def field(self, w):
        if w.shape != self.q.shape or w[self.K-1, self.K-1] != 0:
            raise ValueError("Check layout and zero mode.")
        return abs(w)**2

    def moments(self, w):
        a, q = self.field(w), self.q
        return a.sum(), (q*a).sum(), (q*q*a).sum()

    def budget(self, w):
        """G=Z-f E and physical dG loss L on the visible square."""
        g = (1.-self.f*self.qi)*self.field(w)
        return .5*g.sum(), ((self.alpha+self.nu*self.q)*g).sum()

    def losses(self, w, rhs):
        d = -(w.conj()*rhs).real
        return (self.qi*d).sum(), d.sum()  # E,Z


def jh(grid, w, *, cj=1/np.pi, cb=.95, ratio=None):
    """Ordinary global JH or adjusted Gamma if a ratio E_loss/Z_loss is given."""
    if cj < 0 or not 0 <= cb <= 1:
        raise ValueError("Require a nonnegative coefficient and 0 <= C_B <= 1.")
    m0, m1, m2 = grid.moments(w)
    if m0 == 0:
        return np.zeros_like(w)
    if ratio is None:
        gamma = cb*m1/m0
    else:
        if not 0 <= ratio <= .5/grid.K**2:
            raise ValueError("Ratio outside the stated positivity range.")
        gamma = (m1-ratio*m2)/(m0-ratio*m1)
    lam = (cj*np.pi/grid.K)**6*np.sqrt(m2)
    return lam*grid.q*(gamma-grid.q)*w


def jfm_coefficient(K=32, amplitude=2., cb=.95):
    """Guan & Hassanzadeh (2026), Eq. (3.13), continuum radial convention."""
    return (amplitude/2)**(-.25)/np.pi*(1.-cb/np.log(K))**(-1./6)


def lattice_coefficient(grid, *, amplitude=2., cb=.95, disk=False, minimum=1):
    """Geometric sensitivity of a power-law proxy. Does not fit observations."""
    q = grid.q
    s = q >= minimum**2
    if disk:
        s &= q < grid.K**2
    y = q[s].astype(float)
    if len(y) == 0:
        raise ValueError("Empty support.")
    moments = amplitude/np.pi*np.array([np.sum(y**i) for i in (-1, 0, 1)])
    m0, m1, m2 = moments
    c = grid.K/np.pi*(np.sqrt(m2)*(m2-cb*m1**2/m0))**(-1./6)
    return c, moments


def corner(grid, w):
    """Positive-only fixed diagonal control. Fold directly into the linear part."""
    return -grid.nu*np.maximum(0, grid.q-grid.K**2)*w


@dataclass(frozen=True)
class Carrier:
    donor: np.ndarray
    receiver: np.ndarray
    low: np.ndarray

    def apply(self, w):
        """Two real reductions per group. 'low' and 'donor' have disjoint supports."""
        power = abs(w)**2
        m = power[self.low].sum()
        b = (self.receiver*power).sum()
        return (b*self.low-m*self.donor)*w


def carriers(grid=Square(), *, memory="triad", pooled=False):
    """Precompute the diagonal high-mode drain and carrier backscatter tables.

    pooled=False keeps each actual carrier pair. pooled=True assumes the same
    per-mode power for all four carriers and redistributes the return globally.
    """
    x, y = grid.axes
    q = grid.q
    f = grid.f
    r = grid.kf
    groups = [[(r, 0), (-r, 0)], [(0, r), (0, -r)]]
    if pooled:
        groups = [sum(groups, [])]
    result = []
    for group in groups:
        low = np.zeros(q.shape, bool)
        d, t = np.zeros(q.shape), np.zeros(q.shape)
        for u, v in group:
            low |= (x == u) & (y == v)
            mask = np.maximum(abs(x+u), abs(y+v)) >= grid.K
            h = ((x+u)**2+(y+v)**2)[mask]
            p = q[mask]
            c = (x*v-y*u)[mask]
            a = c*(1/f-1/p)
            b = c*(1/h-1/f)
            e = c*(1/p-1/h)
            if memory == "triad":
                tau = 1/(3*grid.alpha+grid.nu*(h+p+f))
            elif memory == "static":
                tau = 1/(grid.alpha+grid.nu*h)
            elif memory == "unit":
                tau = 1.  # coefficient of t in short-time expansion
            else:
                raise ValueError(memory)
            d[mask] -= tau*a*b/len(group)
            t[mask] += tau*a*e/len(group)
        result.append(Carrier(d, t, low))
    return result


def carrier_rhs(tables, w):
    return sum((t.apply(w) for t in tables), start=np.zeros_like(w))


def gain_from_averages(mean_L, delta_G_over_T, mean_model_E, mean_model_Z, f=16):
    """Unconstrained train-only gain. Reject impossible or degenerate calibration."""
    target = -mean_L-delta_G_over_T
    base = mean_model_Z-f*mean_model_E
    if not (np.isfinite(target) and np.isfinite(base) and target >= 0 and base > 0):
        raise ValueError("Check target and model denominator before calibration.")
    return target/base
