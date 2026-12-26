"""Single-frame filtered-vorticity DLeith and SDMM-2, double precision.

See README.md for the equation and truncation conventions. No DNS input is
referenced by the solver. The public API follows ../cuda/batch.py.
"""
import math
import sys
from functools import lru_cache
from pathlib import Path

import cupy as cp
import numpy as np

HERE = Path(__file__).resolve().parent
CUDA = HERE.parent / "cuda"
if str(CUDA) not in sys.path:
    sys.path.insert(0, str(CUDA))
from batch import (Batch, BETA, D, H, Z, features, functions, grid, maps, tables)

# Local tags only. The Batch helpers use 1/2 to mean filtered state with no
# clipping or projection. Do not add these tags to batch.METHODS.
METHODS = {"dynamic": 1, "sdmm2": 2}


def work(model, n):
    """Real 3N/2 Fourier transforms per five-stage step, per member."""
    return {"dynamic": 70., "sdmm2": 180.}[model]


@lru_cache(1)
def dynamic_functions():
    module = cp.RawModule(code=(HERE / "operators.cu").read_text(),
                          options=("-std=c++17",))
    return {name: module.get_function(name) for name in
            ("dyn_products", "dyn_coefficients", "dyn_update")}


def test_filter(n, m, cells):
    # Appendix A (40) uses a circular cutoff at kc=N_LES/2. The simulation
    # grid (and therefore kc) stays the same when changing filter width.
    q = grid(m)[2]
    return np.exp(-q * (2*cells*2*np.pi/n)**2 / 24) * (q <= (n//2)**2)


class Dynamic(Batch):
    """Batched independent runs. x is a C-contiguous normalized complex128 rFFT."""

    def __init__(self, n, model, batch, k, interval=H, cells=2., nu=.001,
                 axis=1, capture=True, scale_invariant=True):
        if (n < 32 or n % 32 or n > 128 or not 1 <= batch <= 128 or
                not 1 <= k <= 10000 or not 0 < interval/k < 1. or
                axis not in (0, 1) or not 1. <= cells <= 4. or not 0. < nu < 1.):
            raise ValueError("invalid problem parameters")
        self.n, self.model, self.batch, self.k = n, model, batch, k
        if not isinstance(scale_invariant, bool):
            raise TypeError("scale_invariant must be bool")
        self.scale_invariant = scale_invariant
        self.test_ratio = 8. if scale_invariant else 1.
        self.code = code = METHODS[model]
        self.m = m = 3*n//2
        self.nf = nf = 14 if code == 2 else 4
        self.nc = nc = 4 if code == 2 else 3
        self.ring = False
        self.u, self.p, self.r = n*(n//2+1), m*(m//2+1), m*m
        self.interval, self.dt, self.nu = interval, interval/k, nu
        self.fade = math.exp(-self.dt * (.1+nu))
        self.load = (1.-self.fade)*math.sqrt(8.)/(.1+nu)
        self.kernels = {**functions(), **dynamic_functions()}
        self.plans = []
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.device_start = cp.cuda.Event()
        self.device_stop = cp.cuda.Event()
        self.capture_steps = math.gcd(4, k)
        self.frames, self.graph = 0, None
        with self.stream:
            self.info, self.lhs, self.fac, self.force = map(
                cp.asarray, tables(n, code, cells, nu, axis, self.dt))
            self.idx, self.offset = map(cp.asarray, maps(n, m)[:2])
            self.test = cp.asarray(test_filter(n, n, cells))
            # Two scales in a single cuFFT plan. T is applied to the input
            # before each test-level derivative. P_{2d} also has different
            # derivative prefactors from P_d.
            base = features(n, m, code, cells)
            wide = features(n, m, code, 2*cells) * test_filter(n, m, cells)
            self.f = cp.asarray(np.concatenate((base, wide)))
            if self.f.shape != (2*nf, m, m//2+1):
                raise ValueError("incorrect harmonic table")
            self.io_shape = (batch, n, n//2+1)
            self.obs = cp.zeros((batch, 24), D)
            self.x = cp.zeros(self.io_shape, Z)
            self.w = cp.zeros_like(self.x)
            self.acc = cp.zeros_like(self.x)
            self.probe = cp.zeros_like(self.x)
            self.lift = cp.empty((batch, 2*nf, self.p), Z)
            self.real = cp.empty((batch, 2*nf, self.r), D)
            self.physical = cp.empty((batch, 2*nc, self.r), D)
            self.out = cp.empty((batch, 2*nc, self.p), Z)
            self.back = self.make_fft(2*nf, False)
            self.forward = self.make_fft(2*nc, True)
            self.archive = cp.empty((2, *self.io_shape), Z)
            self.begin()
            self.advance()
            self.stream.synchronize()
            if capture:
                self.stream.begin_capture()
                for _ in range(self.capture_steps):
                    self.advance()
                self.graph = self.stream.end_capture()
                self.graph.launch(self.stream)
                self.stream.synchronize()

    def stage(self, s):
        b, n, u, p, r, nf, nc = (self.batch, self.n, self.u, self.p,
                                  self.r, self.nf, self.nc)
        self.launch("base_prep", b*2*nf*p, b, u, p, 2*nf, self.idx, self.f,
                    self.w, self.lift)
        self.back(self.lift, self.real)
        self.launch("dyn_products", b*2*r, b, r, nf, nc, self.real, self.physical)
        self.forward(self.physical, self.out)
        self.launch("dyn_coefficients", b*256, n, u, p, r, nc, D(self.test_ratio), self.offset,
                    self.test, self.out, self.obs)
        self.launch("dyn_update", b*u, b, n, s, u, p, r, nc, D(BETA[s]),
                    self.offset, self.out, self.obs, self.lhs, self.fac,
                    self.force, self.w, self.acc, self.probe)

    def rhs(self, x):
        # A diagnostic starts a new state, so run(None, ...) must not pick up
        # an old trajectory after this call.
        self.frames = 0
        return super().rhs(x)
