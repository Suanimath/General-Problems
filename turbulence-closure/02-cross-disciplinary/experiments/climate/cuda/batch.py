"""Batched independent KF256 LES trajectories, all fields complex128/float64.

External inputs and outputs are normalized coarse Fourier coefficients.
Graph capture contains only the stepping operations. Neither spectral
observations nor the DNS file are referenced by the kernels.
"""
import ctypes as ct
import math
import os
import sys
from pathlib import Path
from functools import lru_cache
from time import perf_counter_ns
import numpy as np
import cupy as cp

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from solver_long import METHODS as BASE, work as base_work, STATS, H
from run_kf import grid

Z=np.complex128
D=np.float64
I=np.int32
BETA=(0.,-.4178904745,-1.192151694643,-1.697784692471,-1.514183444257)
ABSCISSA=(0.,.1496590219993,.3704009573644,.6222557631345,.9582821306748,1.)
COEFF=(.1496590219993,.3792103129999,.8229550293869,.6994504559488,.1530572479681)
METHODS={**BASE,"line":-3}


def work(m,n):
    return 29. if m=="line" else base_work(m,n)


def checked(value):
    if value:
        raise RuntimeError(f"cuFFT status {value}")


@lru_cache(1)
def fft_api():
    f=ct.CDLL("libcufft.so.11")
    p,i=ct.c_void_p,ct.c_int
    f.cufftPlanMany.argtypes=[p,i,p,p,i,i,p,i,i,i,i]
    f.cufftDestroy.argtypes=[i]
    f.cufftSetStream.argtypes=[i,p]
    for fn in (f.cufftExecZ2D,f.cufftExecD2Z):
        fn.argtypes=[i,p,p]
    return f


class FFT:
    """Fixed-buffer cuFFT plans with standard contiguous batch geometry."""
    def __init__(self,m,batch,stream,forward):
        self.api=f=fft_api()
        h=ct.c_int(0)
        grid=(ct.c_int*2)(m,m)
        shape=m*m,m*(m//2+1)
        if not forward:
            shape=shape[::-1]
        kind=0x6a if forward else 0x6c
        checked(f.cufftPlanMany(ct.byref(h),2,grid,None,1,shape[0],None,1,shape[1],kind,batch))
        self.handle=h.value
        self.exec=f.cufftExecD2Z if forward else f.cufftExecZ2D
        checked(f.cufftSetStream(h,stream.ptr))

    def __call__(self,source,dest):
        checked(self.exec(self.handle,source.data.ptr,dest.data.ptr))

    def close(self):
        if getattr(self,"handle",0):
            checked(self.api.cufftDestroy(self.handle))
            self.handle=0

    def __del__(self):
        self.close()


@lru_cache(1)
def functions():
    mod=cp.RawModule(code=(HERE/"operators.cu").read_text(),options=("-std=c++17",))
    names="begin_state analyze gate_prep gate_weight base_prep combined_prep contract " \
          "coefficients update finish sample_state"
    return {m:mod.get_function(m) for m in names.split()}


def features(n,m,code,cells):
    x,y,q,iq,_,_=grid(m)
    x,y=np.broadcast_arrays(x,y)
    out=[]
    def add(h,radial):
        d=(x+1j*y)**h
        v=(1j**h)*radial
        out.extend([v*d.real,v*d.imag])
    add(1,iq)
    add(1,1.)
    if code in (2,3):
        a=(np.pi*cells/n)**2/3
        b=a*a/2
        c=a*b/3 if code==3 else 0.
        add(1,.25*b*q)
        add(2,.5*a*iq-.25*c*q)
        add(2,1.)
        add(3,.25*b*iq)
        add(3,1.)
        if code==3:
            add(4,.125*c*iq)
            add(4,1.)
    elif code in (-1,-2):
        add(1,(q/(n//2)**2)**1.25)
    return np.ascontiguousarray(out,dtype=Z)


def maps(n,m):
    # map in both directions, ignoring the coarse Nyquist row and column
    x,y=np.broadcast_arrays(*grid(m)[:2])
    x,y=x.astype(I),y.astype(I)
    r=np.maximum(x,abs(y))
    back=np.where(r<n//2,(y%n)*(n//2+1)+x,-1).astype(I)
    fwd=np.full(n*(n//2+1),-1,dtype=I)
    keep=back.ravel()>=0
    fwd[back.ravel()[keep]]=np.flatnonzero(keep)
    q,iq=grid(m)[2:4]
    d=(q/(n//2)**2)**.75
    # The single outer layer at max(|kx|,|ky|)=K can use 3K synthesis
    # points. The quadratic image at 2K can alias to -K, never to |k|<K.
    stop=n//2+1 if m==3*n//2 else n*17//32
    shell=np.divide(np.sqrt(iq),d,out=np.zeros_like(q),where=(r>=n//2)&(r<stop))
    gate=np.ascontiguousarray([x*d*np.sqrt(iq),y*d*np.sqrt(iq),x*shell,y*shell])
    return back,fwd,gate


def tables(n,code,cells,nu,axis,dt):
    x,y,q,iq=grid(n)[:4]
    g=np.exp(-q*(cells*2*np.pi/n)**2/24)
    k=n//2
    r=np.maximum(x,abs(y))/k
    s=q/(k*k)
    info=np.ascontiguousarray([q,iq,g,r**4,s**3,(r>=.875)&(r<1),
                               np.exp(-6*s**16),np.broadcast_to(1.+(x>0),q.shape),s**2.5])
    force=np.zeros_like(q)
    if axis==1:
        force[4,0]=force[-4,0]=-2.
    else:
        force[0,4]=-2.
    if code in (1,2,3):
        force*=g
    t=.5*dt*np.diff(ABSCISSA)[:,None,None]*(nu*q+.1)
    return info,(1.-t)/(1.+t),np.array(COEFF)[:,None,None]*dt/(1.+t),force


class Batch:
    def __init__(self,n,model,batch,k,interval=H,cells=2.,nu=.001,axis=1,tail=.5,
                 capture=True):
        if (n<32 or n%32 or n>128 or not 1<=batch<=128 or not 1<=k<=10000
                or not 0<interval/k<1. or axis not in (0,1) or not 1.<=cells<=4.
                or not 0.<nu<1 or not 0<=tail<=4):
            raise ValueError("invalid problem parameters")
        self.n=n
        self.model=model
        self.batch=batch
        self.code=code=METHODS[model]
        self.ring=code<0 and code!=-5
        self.m=m=25*n//16 if self.ring and model!="line" else 3*n//2
        self.nf=nf={3:18,2:14,-1:6,-2:6}.get(code,4)
        self.u=n*(n//2+1)
        self.p=m*(m//2+1)
        self.r=m*m
        self.k=k
        self.interval=interval
        self.dt=dt=interval/k
        self.nu=nu
        self.tail=tail
        self.fade=math.exp(-dt*(.1+nu))
        self.load=(1.-self.fade)*math.sqrt(8.)/(.1+nu)
        self.kernels=functions()
        self.plans=[]
        self.stream=cp.cuda.Stream(non_blocking=True)
        self.graph=None
        self.device_start=cp.cuda.Event()
        self.device_stop=cp.cuda.Event()
        self.capture_steps=math.gcd(4,k)
        self.frames=0
        with self.stream:
            self.info,self.lhs,self.fac,self.force=map(cp.asarray,tables(n,code,cells,nu,axis,dt))
            self.idx,self.offset,self.op=map(cp.asarray,maps(n,m))
            self.f=cp.asarray(features(n,m,code,cells))
            if self.f.shape[0]!=nf:
                raise ValueError("incorrect number of harmonics")
            self.obs=cp.zeros((batch,24),D)
            self.io_shape=(batch,n,n//2+1)
            self.x=cp.zeros(self.io_shape,Z)
            self.w=cp.zeros_like(self.x)
            self.acc=cp.zeros_like(self.x)
            self.phase=cp.zeros_like(self.x)
            self.probe=cp.zeros_like(self.x)
            self.lift=cp.empty((batch,nf,self.p),Z)
            self.real=cp.empty((batch,nf,self.r),D)
            self.physical=cp.empty((batch,self.r),D)
            self.out=cp.empty((batch,self.p),Z)
            self.back=self.make_fft(nf,False)
            self.forward=self.make_fft(1,True)
            self.vector=cp.empty((batch,2,self.r) if self.ring else (1,),D)
            if self.ring:
                self.gate=cp.empty((batch,2,self.p),Z)
                self.weighted=cp.empty_like(self.vector)
                self.inv2=self.make_fft(2,False)
                self.fwd2=self.make_fft(2,True)
            self.archive=cp.empty((2,*self.io_shape),Z)
            self.begin()
            self.advance()
            self.stream.synchronize()
            if capture:
                self.stream.begin_capture()
                for _ in range(self.capture_steps):
                    self.advance()
                self.graph=self.stream.end_capture()
                self.graph.launch(self.stream)
                self.stream.synchronize()

    def make_fft(self,f,forward):
        plan=FFT(self.m,self.batch*f,self.stream,forward)
        self.plans.append(plan)
        return plan

    def launch(self,name,threads,*args):
        blocks=(threads+255)//256
        self.kernels[name]((blocks,),(256,),tuple(I(v) if type(v) is int else v for v in args),
                           stream=self.stream)

    def begin(self):
        self.launch("begin_state",self.batch*256,self.code,self.u,self.info,self.x,
                    self.w,self.acc,self.obs)

    def stage(self,s):
        b,n,c,u,p,f,r=self.batch,self.n,self.code,self.u,self.p,self.nf,self.r
        if self.ring:
            if s<=0 or c in (-1,-2,-4):
                self.launch("analyze",b*256,c,n,u,self.w,self.info,self.obs)
                self.launch("gate_prep",b*p,b,c,n,u,p,self.idx,self.op,self.obs,
                            self.w,self.gate,self.phase)
                self.inv2(self.gate,self.vector)
                self.launch("gate_weight",b*256,r,self.obs,self.vector,self.weighted)
                self.fwd2(self.weighted,self.gate)
            self.launch("combined_prep",b*p,b,c,u,p,f,self.idx,self.f,self.op,self.obs,
                        self.w,self.phase,self.gate,self.lift)
        else:
            self.launch("base_prep",b*p*f,b,u,p,f,self.idx,self.f,self.w,self.lift)
        self.back(self.lift,self.real)
        self.launch("contract",b*r,b,n,r,f,self.real,self.vector,self.obs,self.physical)
        self.forward(self.physical,self.out)
        if c<0 or c in (4,5):
            self.launch("coefficients",b*256,c,n,u,p,r,D(self.nu),D(self.tail),self.w,
                        self.info,self.offset,self.out,self.phase,self.obs)
        self.launch("update",b*u,b,c,s,u,p,r,D(BETA[s]),self.offset,self.out,self.phase,
                    self.info,self.obs,self.lhs,self.fac,self.force,self.w,self.acc,self.probe)

    def advance(self):
        for s in range(5):
            self.stage(s)
        self.launch("finish",self.batch*256,self.code,self.u,self.k,D(self.fade),
                    D(self.load),self.info,self.w,self.obs)

    def check(self,x):
        if (x.dtype!=Z or x.shape!=self.io_shape or not x.flags.c_contiguous or
                not np.isfinite(x).all() or np.any(x[:,0,0]) or np.any(x[:,self.n//2])
                or np.any(x[:,:,-1])):
            raise ValueError("expected normalized, finite, contiguous rFFT, mean and Nyquists zero")

    def rhs(self,x):
        self.check(x)
        with self.stream:
            self.x.set(x)
            self.begin()
            self.stage(-1)
            return self.probe.get()

    def snapshot(self,t):
        self.launch("sample_state",self.batch*self.u,self.batch,self.code,self.u,
                    t,self.info,self.w,self.archive)

    def run(self,x,frames):
        # With x=None, pick up the preceding block without transfer or reset.
        if not 1<=frames<=500 or (x is None and self.frames==0):
            raise ValueError("invalid block size or missing starting state")
        if x is not None:
            self.check(x)
        with self.stream:
            if self.archive.shape[0]<frames+1:
                self.archive=cp.empty((frames+1,*self.io_shape),Z)
            self.stream.synchronize()
            start=perf_counter_ns()
            if x is not None:
                self.frames=0
                self.x.set(x)
            self.device_start.record(self.stream)
            if x is not None:
                self.begin()
            self.snapshot(0)
            for t in range(1,frames+1):
                if self.graph is None:
                    for _ in range(self.k):
                        self.advance()
                else:
                    for _ in range(self.k//self.capture_steps):
                        self.graph.launch(self.stream)
                self.snapshot(t)
            self.device_stop.record(self.stream)
            self.device_stop.synchronize()
            gpu_s=cp.cuda.get_elapsed_time(self.device_start,self.device_stop)/1000
            fields=self.archive[:frames+1].get()
            obs=self.obs.get()
            seconds=(perf_counter_ns()-start)*1.e-9
            self.frames+=frames
        return fields,obs,dict(device_s=gpu_s,wall_s=seconds)

    def close(self):
        self.stream.synchronize()
        self.graph=None
        for plan in self.plans:
            plan.close()
        self.plans=[]
