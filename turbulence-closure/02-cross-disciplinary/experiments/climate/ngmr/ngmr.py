"""FP64 GPU port of LES_w_TR, with KF256 filtering and a common LES band.

The model receives a single filtered vorticity frame. Two traceless stress
components are initialized to zero and retained across run(None, ...) calls.
Equations, upstream source links and differences are documented in README.md.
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
from batch import ABSCISSA, BETA, COEFF, Batch, D, H, Z, functions, maps, tables

METHODS = {"ngmr": 2}  # Batch code 2 uses filtered input, forcing and output.


def work(model, n):
    """Real padded FFTs per member per five-stage CN/RK step."""
    return {"ngmr": 120.}[model]


@lru_cache(1)
def ngmr_functions():
    module = cp.RawModule(code=(HERE / "operators.cu").read_text(),
                          options=("-std=c++17",))
    return {name: module.get_function(name) for name in
            ("ng_pack", "ng_products", "ng_average", "ng_step", "ng_check")}


class NGMR(Batch):
    """Same input, timing, archive and failure protocol as ../cuda/batch.py."""

    def __init__(self, n, model="ngmr", batch=1, k=190, interval=H, cells=2.,
                 nu=.001, axis=1, capture=True):
        if (n < 32 or n % 32 or n > 128 or not 1 <= batch <= 128 or
                not 1 <= k <= 10000 or not 0 < interval/k < 1. or
                axis not in (0, 1) or not 1. <= cells <= 4. or not 0. < nu < 1.):
            raise ValueError("invalid problem parameters")
        self.n, self.model, self.batch, self.k = n, model, batch, k
        self.code = METHODS[model]
        self.m = m = 3*n//2
        self.u, self.p, self.r = n*(n//2+1), m*(m//2+1), m*m
        self.nf, self.nc = 18, 6
        self.ring = False
        self.interval, self.dt, self.nu = interval, interval/k, nu
        self.delta = 2*np.pi*cells/n
        self.sigma2 = self.delta**2/12.
        self.fade = math.exp(-self.dt*(.1+nu))
        self.load = (1.-self.fade)*math.sqrt(8.)/(.1+nu)
        self.kernels = {**functions(), **ngmr_functions()}
        self.plans = []
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.device_start = cp.cuda.Event()
        self.device_stop = cp.cuda.Event()
        self.capture_steps = math.gcd(4, k)
        self.frames, self.graph = 0, None
        with self.stream:
            info, _, _, force = tables(n, self.code, cells, nu, axis, self.dt)
            self.info, self.force = cp.asarray(info), cp.asarray(force)
            self.generate = cp.asarray(np.exp(-(1.5*self.delta)**2*info[0]/24))
            self.idx, self.offset = map(cp.asarray, maps(n, m)[:2])
            self.io_shape = (batch, n, n//2+1)
            self.obs = cp.zeros((batch,24), D)
            self.x = cp.zeros(self.io_shape, Z)
            self.w = cp.zeros_like(self.x)
            self.acc = cp.zeros_like(self.x)
            self.probe = cp.zeros_like(self.x)
            self.stress = cp.zeros((batch,2,n,n//2+1), Z)
            self.stress_acc = cp.zeros_like(self.stress)
            self.stress_probe = cp.zeros_like(self.stress)
            self.hyper = cp.empty((batch,2), D)
            self.lift = cp.empty((batch,self.nf,self.p), Z)
            self.real = cp.empty((batch,self.nf,self.r), D)
            self.physical = cp.empty((batch,self.nc,self.r), D)
            self.means = cp.empty((batch,2,self.r), D)
            self.out = cp.empty((batch,self.nc,self.p), Z)
            self.back = self.make_fft(self.nf, False)
            self.forward = self.make_fft(self.nc, True)
            self.archive = cp.empty((2,*self.io_shape), Z)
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

    def begin(self):
        super().begin()
        self.stress.fill(0.)
        self.stress_acc.fill(0.)

    def stage(self, s):
        b,n,u,p,r = self.batch, self.n, self.u, self.p, self.r
        self.launch("ng_pack", b*p, b,n,u,p,self.idx,self.info,
                    self.w,self.stress,self.lift)
        self.back(self.lift, self.real)
        self.launch("ng_products", b*r, b,r,D(self.sigma2),
                    self.real,self.physical,self.means)
        self.forward(self.physical, self.out)
        self.launch("ng_average", b*256, r,s,D(self.sigma2**3),D(self.delta),
                    self.means,self.hyper,self.obs)
        mu = .5*self.dt*(ABSCISSA[s+1]-ABSCISSA[s]) if s>=0 else 0.
        self.launch("ng_step", b*u, b,n,s,u,p,r,D(BETA[s]),D(COEFF[s]*self.dt),
                    D(mu),D(self.nu),self.offset,self.info,self.generate,self.force,
                    self.hyper,self.obs,self.out,self.w,self.stress,self.acc,
                    self.stress_acc,self.probe,self.stress_probe)

    def advance(self):
        super().advance()
        self.launch("ng_check", self.batch*256, self.u,self.w,self.stress,self.obs)

    def rhs(self, x):
        # A fresh zero-stress probe invalidates any previous continuation.
        self.frames = 0
        return super().rhs(x)

    def memory(self):
        """Copy the two normalized stress spectra for verification, outside run."""
        with self.stream:
            return self.stress.get()

    def inspect(self):
        """Diagnostic only: explicit RHSs and both sixth-order coefficients.

        This does not supply any external stress data or reset an ongoing run.
        """
        if not self.frames:
            raise ValueError("run a block before inspecting a coupled state")
        with self.stream:
            self.stage(-1)
            return self.probe.get(), self.stress_probe.get(), self.hyper.get()
