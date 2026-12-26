"""Single-threaded dealiased Fourier vorticity equation on [0,2*pi)^2.

Arrays are [y,x], rfft2 coefficients include normalization by grid area.
Only a single authorized training frame can be loaded through this module.
"""
from pathlib import Path
import math
import h5py
import numpy as np
from scipy import fft

NU = 1/20000
DRAG = .1
LES = 128


def ft(v):
    return fft.rfft2(v, norm="forward", workers=1)


def inv(v):
    return fft.irfft2(v, norm="forward", workers=1)


def truncate(v, n):
    n0 = v.shape[-2]
    assert n%2 == n0%2 == 0 and v.shape[-1] == n0//2+1
    m = min(n0, n)//2
    out = np.zeros((*v.shape[:-2], n, n//2+1), dtype=v.dtype)
    out[..., :m, :m] = v[..., :m, :m]
    out[..., 1-m:, :m] = v[..., 1-m:, :m]
    return out


def initial(folder):
    path = Path(folder)/"Case1-train.mat"
    with h5py.File(path, "r") as h:
        omega = h["Omega"]
        if omega.shape != (1024, 1024, 100):
            raise ValueError("expected Case 1 training data")
        # Each HDF5 chunk spans all frame indices. Narrow spatial slabs bound
        # the HDF5 decompression workspace while exposing only frame 0.
        frame = np.empty((1024, 1024), dtype=np.float64)
        for j in range(0, 1024, 32):
            frame[j:j+32] = omega[:, j:j+32, 0].T
    if not np.isfinite(frame).all():
        raise ValueError("nonfinite training field")
    raw = ft(frame)
    if not (abs(raw[0, 4].real+.6411336837640662) < 1e-10 and
            abs(raw[4, 0].real-.228642626930549) < 1e-10):
        raise ValueError("training frame or axis convention differs from the protocol")
    raw[0, 0] = 0
    return truncate(raw, 1024)


class Grid:
    def __init__(self, n, filtered=True, nu=NU, drag=DRAG, forced=True, backend="scipy"):
        self.backend = backend
        assert n >= 16 and n%4 == 0
        self.n = n
        self.h = n//2
        self.pad = n*3//2
        self.shape = (n, self.h+1)
        self.x = fft.rfftfreq(n, 1/n)[None, :]
        self.y = fft.fftfreq(n, 1/n)[:, None]
        self.q = self.x**2+self.y**2
        self.iq = np.zeros_like(self.q)
        np.divide(1., self.q, out=self.iq, where=self.q > 0)
        self.width = 4*math.pi/n
        self.gauss = np.exp(-self.width**2*self.q/24)
        self.g = self.gauss if filtered else np.ones(self.shape)
        self.sqweights = np.where(self.x == 0, 1., 2.)
        self.bins = np.rint(np.sqrt(self.q)).astype(int)
        self.nu, self.drag = nu, drag
        self.force = np.zeros(self.shape, dtype=complex)
        if forced:
            self.force[0, 4] = -2*self.g[0, 4]

    def project(self, raw):
        return truncate(raw, self.n)*self.g

    def dot(self, v, w):
        return float(np.sum(self.sqweights*(v.real*w.real+v.imag*w.imag)))


class Products:
    """Evaluate the Jacobian and Gaussian gradient corrections via derivatives.

    For order r, each product uses order-(r+1) derivatives of psi and omega.
    Since omega=-laplacian(psi), third and fourth derivatives of psi can replace
    first and second derivatives of omega when already available.
    """
    def __init__(self, grid, order=0):
        self.grid, self.order = grid, order
        p, n = grid.pad, grid.n
        self.rows = []
        memo = {}
        self.ops = []

        def deriv(kind, s):
            first = len(self.rows)
            for j in range(s+1):
                op = (1j*grid.x)**(s-j)*(1j*grid.y)**j
                if kind == "psi":
                    op *= grid.iq
                self.rows.append(op)
            memo[kind, s] = slice(first, len(self.rows))

        for s in range(1, order+2):
            deriv("psi", s)
        for s in range(1, order+2):
            if s+2 > order+1:
                deriv("omega", s)
            slot = ("omega", s) if ("omega", s) in memo else ("psi", s+2)
            self.ops.append((memo["psi", s], memo[slot], slot[0] == "psi",
                            [(grid.width**2/12)**(s-1)/math.factorial(j)/math.factorial(s-1-j)
                             for j in range(s)]))
        self.mult = np.stack(self.rows)
        del self.rows
        self.fft = None
        if grid.backend == "fftw":
            from fastfft import RealFFTs
            self.fft = RealFFTs(p, len(self.mult))
        else:
            self.padded = np.zeros((len(self.mult), p, p//2+1), complex)
        self.pad_out = (slice(None), slice(None, n//2), slice(None, n//2))
        self.pad_neg = (slice(None), slice(1-n//2, None), slice(None, n//2))

    def derivatives(self, w):
        if self.fft:
            return self.fft.derivatives(self.mult, w)
        # The padding stays zero. scipy.irfft2 does not overwrite its input.
        for sl in (self.pad_out, self.pad_neg):
            np.multiply(self.mult[sl], w[sl[1:]], out=self.padded[sl])
        return inv(self.padded)

    def evaluate(self, w):
        d = self.derivatives(w)
        extra = None
        for r, (sa, sb, reuse, weights) in enumerate(self.ops):
            a = d[sa]
            b = d[sb]
            if reuse:
                b = -(b[:-2]+b[2:])
            # u=psi_y, v=-psi_x. The returned sign is that of the RHS.
            if r == 0:
                adv = a[0]*b[1]-a[1]*b[0]
            else:
                for j, coef in enumerate(weights):
                    term = coef*(a[j]*b[j+1]-a[j+1]*b[j])
                    if extra is None:
                        extra = term
                    else:
                        extra += term
        def project(v):
            z = self.fft.forward(v, self.grid.n) if self.fft else truncate(ft(v), self.grid.n)
            z[0, 0] = 0
            return z
        return project(adv), None if extra is None else project(extra)


class Operator:
    def __init__(self, grid, method):
        self.g = grid
        self.method = method
        variant = method in ("ab001", "ab010", "ab011", "ab100", "ab101", "ab110", "cap", "band")
        order = 0 if variant else {"bare": 0, "dns": 0, "visible": 0,
                 "ngm4": 2, "ngm6": 3, "ring0": 0, "ring1": 0}[method]
        self.products = Products(grid, order)
        if method == "ring0":
            from ring import Ring
            self.ring = Ring(grid)
        if method == "ring1" or variant:
            from ring import DynamicRing
            self.ring = DynamicRing(grid, switches=method[2:] if method.startswith("ab") else "111",
                                    fixed=.75 if method == "cap" else None, regularized=method == "band")

    def __call__(self, w):
        a, c = self.products.evaluate(w)
        if self.method == "visible":
            total = self.g.g*self.products.evaluate(w/self.g.g)[0]
            c = total-a
        if hasattr(self, "ring"):
            c = self.ring.total(w)-a
        return a, c


class Stepper:
    def __init__(self, grid, method, dt, scheme="E1"):
        self.g, self.dt, self.scheme = grid, dt, scheme
        self.op = Operator(grid, method)
        self.prev = None
        self.prev_s = None
        self.lhs = 1+dt*(grid.drag+.5*grid.nu*grid.q)
        self.rhs = 1-.5*dt*grid.nu*grid.q
        if scheme not in ("E1", "AB2"):
            raise ValueError("unknown SGS integration rule")

    def advance(self, w):
        a, s = self.op(w)
        adv = a.copy() if self.prev is None else 1.5*a-.5*self.prev
        self.prev = a
        if s is not None:
            if self.scheme == "AB2":
                adv += s if self.prev_s is None else 1.5*s-.5*self.prev_s
            else:
                adv += s
        self.prev_s = s
        out = (self.rhs*w+self.dt*(adv+self.g.force))/self.lhs
        return out, adv, a, s
