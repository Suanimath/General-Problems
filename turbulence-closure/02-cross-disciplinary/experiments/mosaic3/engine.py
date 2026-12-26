"""Four real transforms, fused with the registered two-phase history recurrence."""
from functools import lru_cache
from time import perf_counter
import numpy as np
from stress import HERE,PREV,Shape,Spectral,VISC,step_size,geometry,TAPS
from mosaic2.engine import Alternating,Engine as previous,ct,cp,library,kernels,I,F,Z


def source():
    """Keep the clock, startup and compensated update identical to round two."""
    old=(PREV/"diagonal.cu").read_text()
    common=old[:old.index('extern "C"')]
    advance=old[old.index('extern "C" __global__ void update'):]
    changes=[
        ("const float *screen","const float2 *screen"),
        ("Z *first){","Z *first,int stride){"),
        ("mul(screen[i],turn(raw0[j],rot,-s))","project(raw0,j,stride,screen[i],rot,-s)"),
        ("mul(screen[i],turn(raw1[j],rot,s))","project(raw1,j,stride,screen[i],rot,s)")]
    for a,b in changes:
        if advance.count(a)!=1:
            raise ValueError(("registered update changed",a))
        advance=advance.replace(a,b)
    return "\n".join([common,(HERE/"project.cu").read_text(),advance])


@lru_cache(None)
def operators():
    mod=cp.RawModule(code=source(),options=("-std=c++17",))
    return {k:mod.get_function(k) for k in ("momentum","deviator","update")}


def build(n,p,h,nu):
    m,_=p.layout(n)
    x,y,keep,iq,left,right,d,force,phase=geometry(n,p,h,nu,True)
    index=np.where(keep,(x%m)*(m//2+1)+y,-1).astype(I)
    slots=index[keep]
    if len(np.unique(slots))!=len(slots) or 0 in slots:
        raise ValueError("noninjective lift")
    src=np.full(m*(m//2+1),-1,I)
    src[slots]=np.flatnonzero(keep)
    lift=np.zeros((len(src),2),F)
    lift[slots,0]=(y*left*iq)[keep]
    lift[slots,1]=(-x*left*iq)[keep]
    projection=np.stack([x*y*right,(x*x-y*y)*right],axis=-1)/(m*m)
    delta=np.expm1(-h*d)
    weight=np.stack([delta,np.exp(-.5*h*d),-delta/d,d*0],axis=-1)
    a,b=TAPS[p.scheme]
    taps=np.zeros(9,dtype=F)
    taps[:len(b)]=b
    taps[5:4+len(a)]=-np.cumsum(a[:0:-1])[::-1]
    return (index,src,lift,phase.astype(Z),projection.astype(F),weight.astype(F),taps),force[0,4]


class Momentum(Alternating):
    def __init__(self,n,method,frames=4,dt=None,viscosity=VISC,capture=True):
        t=perf_counter()
        self.frames,self.cap,self.method,self.dual=frames,capture,method,False
        self.n=n
        self.m=m=method.layout(n)[0]
        self.u=u=n*(n//2+1)
        self.r,self.p=m*m,m*(m//2+1)
        self.dt=step_size(n) if dt is None else dt
        self.h=h=self.dt/2.
        self.stream=cp.cuda.Stream(non_blocking=True)
        self.events=(cp.cuda.Event(),cp.cuda.Event())
        self.plans=[]
        self.graphs={}
        self.calls={**kernels(),**operators()}
        self.boot=2
        with self.stream:
            constants,force=build(n,method,h,viscosity)
            (self.index,self.src,self.features,self.phase,self.screen,
                 self.weight,self.tap)=map(cp.asarray,constants)
            self.extra=(I(self.p),)
            self.fx,self.fy=F(force.real),F(force.imag)
            self.input=cp.zeros((2,n,n),F)
            self.v=cp.empty((2,u),Z)
            self.w=cp.zeros(u,Z)
            self.state=[cp.empty_like(self.w) for _ in range(8)]
            self.signal=cp.empty((2,self.p),Z)
            self.xx=cp.empty_like(self.signal)
            self.yy=cp.empty_like(self.signal)
            self.real=cp.empty((2,self.r),F)
            self.archive=cp.zeros((frames,u),Z)
            self.out=cp.empty((frames,2,u),Z)
            self.spatial=cp.empty((frames,2,n,n),F)
            self.initial_fft=self.fft(n,2,True)
            self.back=self.fft(m,2,False)
            self.forward=self.fft(m,2,True)
            self.final_fft=self.fft(n,2*frames,False)
            self.begin()
            self.advance(True)
            self.advance(False)
            self.finish()
            self.stream.synchronize()
            if capture:
                self.capture("startup",1,True)
                self.capture("one",1,False)
                self.capture("ten",10,False)
                self.stream.synchronize()
        self.plan_s=perf_counter()-t

    def nonlinear(self,w,s,out):
        self.call("momentum",self.p,self.p,s,self.src,self.features,self.phase,w,self.signal)
        self.back(self.signal,self.real)
        self.call("deviator",self.r,self.r,self.real)
        self.forward(self.real,out)


class Peer:
    # The benchmark constructs an authenticated native interface for both JAX solvers.
    native=None

    def __init__(self,n):
        t=perf_counter()
        from optimized import FourierMosaic
        if Peer.native is None:
            raise RuntimeError("missing native Mosaic interface")
        self.plan=FourierMosaic(Peer.native).plan(n)
        self.plan_s=perf_counter()-t

    def solve(self,v):
        return self.plan.solve(v)

    def close(self):
        self.plan=None


def Engine(n,method,**kwargs):
    if isinstance(method,Spectral):
        if kwargs:
            raise ValueError("peer runs at upstream settings")
        return Peer(n)
    if isinstance(method,Shape):
        return Momentum(n,method,**kwargs)
    return previous(n,method,**kwargs)
