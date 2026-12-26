"""FP64 spectral port of van Gastelen et al., 2026, discrete equation (23)."""
from functools import lru_cache
import math
from pathlib import Path
import sys

import cupy as cp

if __package__:
    from .symbols import CS, METHODS, multipliers, work
else:
    from symbols import CS, METHODS, multipliers, work
HERE = Path(__file__).resolve().parent
CUDA = HERE.parent / "cuda"
if str(CUDA) not in sys.path:
    sys.path.insert(0,str(CUDA))
from batch import BETA, Batch, D, H, Z, functions, maps, tables


@lru_cache(1)
def smag_functions():
    module = cp.RawModule(code=(HERE/"operators.cu").read_text(),options=("-std=c++17",))
    return {name:module.get_function(name) for name in ("smag_flux","smag_step")}


class Smag(Batch):
    """Static C_s independent of Gaussian target width; same output as Batch."""

    def __init__(self,n,model="smag",batch=1,k=190,interval=H,cells=2.,
                 nu=.001,axis=1,capture=True):
        if (n not in CS or model not in METHODS or not 1<=batch<=128 or
                not 1<=k<=10000 or not 0<interval/k<1. or
                axis not in (0,1) or not 1.<=cells<=4. or not 0.<nu<1.):
            raise ValueError("unsupported Smagorinsky configuration")
        self.n,self.model,self.batch,self.k = n,model,batch,k
        self.code = METHODS[model]
        self.cs = CS[n]
        self.length2 = (self.cs*2*math.pi/n)**2
        self.m = m = 3*n//2
        self.u,self.p,self.r = n*(n//2+1), m*(m//2+1), m*m
        self.nf,self.nc = 7,2
        self.ring = False
        self.interval,self.dt,self.nu = interval,interval/k,nu
        self.fade = math.exp(-self.dt*(.1+nu))
        self.load = (1.-self.fade)*math.sqrt(8.)/(.1+nu)
        self.kernels = {**functions(), **smag_functions()}
        self.plans = []
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.device_start = cp.cuda.Event()
        self.device_stop = cp.cuda.Event()
        self.capture_steps = math.gcd(4,k)
        self.frames,self.graph = 0,None
        with self.stream:
            self.info,self.lhs,self.fac,self.force = map(
                cp.asarray,tables(n,self.code,cells,nu,axis,self.dt))
            self.idx,self.offset = map(cp.asarray,maps(n,m)[:2])
            self.f = cp.asarray(multipliers(n))
            self.io_shape = (batch,n,n//2+1)
            self.obs = cp.zeros((batch,24),D)
            self.x = cp.zeros(self.io_shape,Z)
            self.w = cp.zeros_like(self.x)
            self.acc = cp.zeros_like(self.x)
            self.probe = cp.zeros_like(self.x)
            self.lift = cp.empty((batch,self.nf,self.p),Z)
            self.real = cp.empty((batch,self.nf,self.r),D)
            self.physical = cp.empty((batch,self.nc,self.r),D)
            self.out = cp.empty((batch,self.nc,self.p),Z)
            self.back = self.make_fft(self.nf,False)
            self.forward = self.make_fft(self.nc,True)
            self.archive = cp.empty((2,*self.io_shape),Z)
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

    def stage(self,s):
        b,n,u,p,r,f = self.batch,self.n,self.u,self.p,self.r,self.nf
        self.launch("base_prep",b*f*p,b,u,p,f,self.idx,self.f,self.w,self.lift)
        self.back(self.lift,self.real)
        self.launch("smag_flux",b*r,b,r,D(self.length2),self.real,self.physical)
        self.forward(self.physical,self.out)
        self.launch("smag_step",b*u,b,n,s,u,p,r,D(BETA[s]),self.offset,self.out,
                    self.lhs,self.fac,self.force,self.w,self.acc,self.probe)

    def rhs(self,x):
        self.frames = 0
        return super().rhs(x)
