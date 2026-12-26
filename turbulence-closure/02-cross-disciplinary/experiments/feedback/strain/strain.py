"""Float64 CPU reference for sharp, global-RMS Jansen--Held closures on [0,2pi)^2.

w is a normalized vorticity rfft2 indexed by [ky,kx], prior to any output
Gaussian. Both Nyquist axes and DC are absent. No GPU or project imports.
"""

from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np


@lru_cache(None)
def grid(n):
    if n < 4 or n % 2:
        raise ValueError("even N required")
    k = n // 2
    x = np.arange(k+1, dtype=float)[None, :]
    y = np.r_[0:k, -k:0].astype(float)[:, None]
    q = x*x + y*y
    keep = (q > 0) & (np.maximum(abs(y), x) < k)
    iq = np.divide(1., q, out=np.zeros_like(q), where=keep)
    mult = np.where(keep, 1.+(x > 0), 0.)
    g = np.exp(-q * (4.*np.pi/n)**2 / 24.)
    for a in (x, y, q, iq, mult, g):
        a.setflags(write=False)
    return x, y, q, iq, mult, g


def validate(w):
    n = len(w)
    if w.shape != (n, n//2+1) or w.dtype != np.complex128:
        raise ValueError("expected a complex128 normalized vorticity half-plane")
    mult = grid(n)[4]
    if not np.isfinite(w).all() or np.any(w[mult == 0]):
        raise ValueError("remove Nyquist and DC before applying the closure")
    err = np.max(abs(w[1:, 0]-w[:0:-1, 0].conj()))
    if err > 2e-13*max(1., np.max(abs(w))):
        raise ValueError("ky partners at kx=0 disagree")


def project(field):
    f = np.asarray(field, dtype=np.float64)
    if f.ndim != 2 or len(f) != f.shape[1]:
        raise ValueError("square physical array needed")
    w = np.fft.rfft2(f, norm="forward")
    w[grid(len(f))[4] == 0] = 0.
    return w


def moments(w):
    """Return M0, M1, M2. JHS runtime can omit the final reduction."""
    validate(w)
    _, _, q, _, mult, _ = grid(len(w))
    p = mult*(w.real**2 + w.imag**2)
    return np.array([p.sum(), (q*p).sum(), (q*q*p).sum()])


def c_from_moments(n, model, m, B=.95, eta=1.):
    """C determined by one assumed set of moments and target enstrophy loss."""
    m0, m1, m2 = m
    if min(m) <= 0 or eta <= 0 or not 0 <= B <= 1:
        raise ValueError("positive moments, positive flux and 0 <= B <= 1 required")
    net = m2 - B*m1*m1/m0
    if net <= 0 or model not in ("JHS", "JHL"):
        raise ValueError("no admissible positive coefficient")
    power, measure = (4, m0) if model == "JHS" else (6, m2)
    return (eta/(net*math.sqrt(measure)))**(1./power)*n/(2.*math.pi)


def spectrum(n, A, kind="continuum", forcing=4):
    """Leading-order or discrete moments for a trial spectrum at eta=1."""
    k = n//2
    if A <= 0 or not k > 1 or n != 2*k:
        raise ValueError("positive A and even N>2 required")
    if kind == "continuum":  # same leading powers as transport's JHL
        return A*np.array([2.*math.log(k), k**2, k**4/2.])
    if kind == "log":        # A is A-prime, not A
        if not 0 < forcing < k:
            raise ValueError("log approximation requires kf < K")
        d = math.log(k/forcing)
        return A*np.array([3.*d, k**2, k**4/2.])/d**(1./3.)
    if kind in ("square", "square_tail"):
        _, _, q, iq, mult, _ = grid(n)
        cut = 1 if kind == "square" else forcing+1
        power = (A/math.pi)*mult*iq*(q >= cut**2)
        return np.array([(power*q**j).sum() for j in range(3)])
    raise ValueError("invalid spectrum")


@dataclass(frozen=True)
class Closure:
    name: str
    C: float
    B: float=.95

    def __post_init__(self):
        if (self.name not in ("JHS", "JHL") or not np.isfinite(self.C)
                or self.C < 0 or not 0 <= self.B <= 1):
            raise ValueError("unknown closure or invalid constants")

    @classmethod
    def from_A(cls, n, name, A=2., B=.95, kind="continuum", forcing=4):
        m = spectrum(n, A, kind, forcing)
        return cls(name, c_from_moments(n, name, m, B), B)

    def equivalent_A(self, n, kind="continuum", forcing=4):
        if self.C == 0:
            raise ValueError("zero amplitude")
        exponent = 8./3. if self.name == "JHS" else 4.
        ref = Closure.from_A(n, self.name, 1., self.B, kind, forcing)
        return (ref.C/self.C)**exponent

    def coefficients(self, w):
        """Return (lambda, gamma). For CUDA only M0, M1 are required by JHS."""
        m0, m1, m2 = moments(w)
        if not m0:
            return 0., 0.
        cd = self.C*(2.*math.pi / len(w))
        lam = cd**4*math.sqrt(m0) if self.name == "JHS" else cd**6*math.sqrt(m2)
        return lam, self.B*m1/m0

    def rhs(self, w):
        q = grid(len(w))[2]
        lam, gamma = self.coefficients(w)
        return lam*q*(gamma-q)*w


def mean_split(model, n, sequence):
    """Return mean lambda, lambda-weighted gamma and mean forward E,Z transfers.

    sequence contains rows [M0,M1,M2] computed on the prescribed same states.
    This utility has no data loader. The zero state contributes zero.
    """
    data = np.asarray(sequence, dtype=float)
    if data.ndim != 2 or len(data) == 0 or data.shape[1] != 3:
        raise ValueError("expected nonempty (T,3) moments")
    m0, m1, m2 = data.T
    if (not np.isfinite(data).all() or np.any(data < 0)
            or np.any((m0 == 0) & ((m1 != 0) | (m2 != 0)))
            or np.any(m1*m1 > (1.+2e-14)*m0*m2)):
        raise ValueError("invalid moments")
    cd = model.C*2.*np.pi/n
    lam = cd**4*np.sqrt(m0) if model.name == "JHS" else cd**6*np.sqrt(m2)
    gam = model.B*np.divide(m1, m0, out=np.zeros_like(m0), where=m0 > 0)
    avg_g = np.dot(lam,gam)/lam.sum() if lam.sum() else 0.
    return lam.mean(), avg_g, np.mean(lam*(1.-model.B)*m1), np.mean(lam*(m2-gam*m1))


def match_enstrophy(n, sequence, target, name="JHS", B=.95):
    """Solve for C at fixed B to match the target mean on fixed states."""
    base = mean_split(Closure(name, 1., B), n, sequence)[3]
    if not np.isfinite(target) or target < 0 or base <= 0:
        raise ValueError("no identifiable nonnegative coefficient")
    exponent = 4 if name == "JHS" else 6
    return Closure(name, float((target/base)**(1./exponent)), B)


def bracket(w):
    """Exact square Galerkin advection using two real velocities, two stresses."""
    validate(w)
    n, k = len(w), len(w)//2
    m = 3*k
    x, y, _, iq, _, _ = grid(n)
    psi = w*iq
    rows = np.arange(n)
    dst = np.where(rows < k, rows, rows-n+m)
    pair = np.zeros((2, m, m//2+1), dtype=np.complex128)
    pair[:, dst, :k+1] = np.array([1j*y*psi, -1j*x*psi])
    u, v = np.fft.irfft2(pair, s=(m, m), axes=(-2,-1), norm="forward")
    st = np.fft.rfft2(np.stack((u*v, u*u-v*v)), axes=(-2,-1), norm="forward")
    uv, diff = st[:, dst, :k+1]
    return ((x*x-y*y)*uv - x*y*diff)*(iq > 0)
