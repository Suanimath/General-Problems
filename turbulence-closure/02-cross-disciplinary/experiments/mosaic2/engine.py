"""CUDA Graph execution. Reuse only the upstream harness and original FFT/I/O code."""
from functools import lru_cache
from time import perf_counter
import numpy as np
from pair import HERE,TAPS,DUAL,FORMULAS,Pair,VISC,step_size,factors
from mosaic.engine import Engine as First,ct,cp,library,kernels,I,F,Z


@lru_cache(None)
def operators():
    text="\n".join((HERE/f).read_text() for f in ("diagonal.cu","dual.cu"))
    mod=cp.RawModule(code=text,options=("-std=c++17",))
    return {s:mod.get_function(s) for s in ("shift_lift","update","twin")}


def build(n,p,h,nu):
    m,_=p.layout(n)
    x,y,valid,iq,left,right,d,force,phase=factors(n,p,h,nu)
    idx=np.where(valid,(x%m)*(m//2+1)+y,-1).astype(I)
    src=np.full(m*(m//2+1),-1,I)
    slots=idx[valid]
    if len(slots)!=len(set(slots)) or 0 in slots:
        raise ValueError("colliding retained modes")
    src[slots]=np.flatnonzero(valid)
    lift=np.zeros((len(src),4),F)
    for k,w in enumerate((y*iq,-x*iq,x,y)):
        lift[slots,k]=(left*w)[valid]
    delta=np.expm1(-h*d)
    weight=np.stack([delta,np.exp(-.5*h*d),-delta/d,d*0.],axis=2).astype(F)
    if p.scheme in DUAL:
        f=FORMULAS[DUAL[p.scheme]].floats()
        c=f["c"]
        stage=np.stack([np.exp(-c*h*d),-np.expm1(-c*h*d)/d,
                        np.exp(-(1.-c)*h*d),np.full_like(d,c)],axis=-1).astype(F)
        taps=np.array([f["u"],*f["r"],*f["a"],*f["b"],*f["d"]],F)
        return (idx,src,lift,phase.astype(Z),(right/(m*m)).astype(F),weight,taps,stage),force[0,4]
    a,b=TAPS[p.scheme]
    c=-np.cumsum(a[:0:-1])[::-1]
    taps=np.zeros(9,dtype=F)
    taps[:len(b)]=b
    taps[5:5+len(c)]=c
    return (idx,src,lift,phase.astype(Z),(right/(m*m)).astype(F),weight,taps),force[0,4]


class Alternating(First):
    def __init__(self,n,method,frames=4,dt=None,viscosity=VISC,capture=True):
        start=perf_counter()
        self.frames=frames
        self.cap=capture
        self.method=p=method
        self.dual=p.scheme in DUAL
        self.n=n
        self.m=m=p.layout(n)[0]
        self.u=u=n*(n//2+1)
        self.r,self.p=m*m,m*(m//2+1)
        self.dt=step_size(n) if dt is None else dt
        self.h=h=self.dt/p.halves
        self.stream=cp.cuda.Stream(non_blocking=True)
        self.events=(cp.cuda.Event(),cp.cuda.Event())
        self.plans=[]
        self.graphs={}
        self.calls={**kernels(),**operators()}
        self.boot=4//p.halves
        with self.stream:
            constants,force=build(n,p,h,viscosity)
            (self.index,self.src,self.features,self.phase,self.screen,
                 self.weight,self.tap)=map(cp.asarray,constants[:7])
            self.extra=(cp.asarray(constants[-1]),cp.empty(u,Z)) if self.dual else ()
            self.fx,self.fy=F(force.real),F(force.imag)
            self.input=cp.zeros((2,n,n),F)
            self.v=cp.empty((2,u),Z)
            self.w=cp.zeros(u,Z)
            self.state=[cp.empty_like(self.w) for _ in range(8)]
            self.signal=cp.empty((4,self.p),Z)
            self.xx=cp.empty(self.p,Z)
            self.yy=cp.empty_like(self.xx)
            self.real=cp.empty((4,self.r),F)
            self.rhs=cp.empty(self.r,F)
            self.archive=cp.zeros((frames,u),Z)
            self.out=cp.empty((frames,2,u),Z)
            self.spatial=cp.empty((frames,2,n,n),F)
            self.initial_fft=self.fft(n,2,True)
            self.back=self.fft(m,4,False)
            self.forward=self.fft(m,1,True)
            self.final_fft=self.fft(n,2*frames,False)
            self.begin()
            self.advance(True)
            self.advance(False)
            self.finish()
            self.stream.synchronize()
            if self.cap:
                self.capture("startup",1,True)
                self.capture("one",1,False)
                self.capture("ten",10,False)
                self.stream.synchronize()
        self.plan_s=perf_counter()-start

    def begin(self):
        super().begin()
        self.state[4].fill(0.)

    def nonlinear(self,w,s,out):
        self.call("shift_lift",self.p,self.p,s,self.src,self.features,self.phase,w,self.signal)
        self.back(self.signal,self.real)
        self.call("advection",self.r,self.r,self.real,self.rhs)
        self.forward(self.rhs,out)

    def stage(self,mode,sign):
        state=self.w if mode<=0 or mode==4 else self.state[5]
        averaged=self.method.rule=="exact" or (0<=mode<4 and self.method.rule!="grid")
        self.nonlinear(state,sign,self.xx)
        if averaged:
            self.nonlinear(state,-sign,self.yy)
        self.call("twin" if self.dual else "update",
              self.u,self.u,mode,sign,int(averaged),int(self.method.rule=="exact"),
              F(self.h),self.fx,self.fy,self.index,self.phase,self.screen,self.weight,self.tap,
              self.xx,self.yy,self.w,*self.state,*self.extra)

    def advance(self,startup):
        # All graph and sample boundaries coincide with a full public interval.
        if self.dual and not startup:
            self.stage(4,1)
            self.stage(5,-1 if self.method.rule=="interlace" else 1)
            return
        for j in range(self.method.halves):
            sign=-1 if j and self.method.rule=="interlace" else 1
            for mode in (range(4) if startup else [-1]):
                self.stage(mode,sign)

    def solve(self,v0,steps=None,every=None):
        n=self.n
        every=round(1/self.dt) if every is None else every
        if (v0.shape!=(n,n,1,2) or v0.dtype!=F or every<1 or
                (steps is not None and steps!=self.frames*every)):
            raise ValueError("invalid common workload")
        a=np.ascontiguousarray(v0[:,:,0,:].transpose(2,0,1))
        with self.stream:
            start,stop=self.events
            start.record(self.stream)
            self.input.set(a)
            self.begin()
            left=self.boot
            for i in range(self.frames):
                b=min(left,every)
                left-=b
                if self.cap:
                    for j in range(b):
                        self.graphs["startup"].launch(self.stream)
                    blocks,rem=divmod(every-b,10)
                    for j in range(blocks):
                        self.graphs["ten"].launch(self.stream)
                    for j in range(rem):
                        self.graphs["one"].launch(self.stream)
                else:
                    for j in range(every):
                        self.advance(j<b)
                cp.copyto(self.archive[i],self.w)
            self.finish()
            y=self.spatial.get()
            stop.record(self.stream)
            stop.synchronize()
            self.device_s=cp.cuda.get_elapsed_time(start,stop)/1.e3
        return np.ascontiguousarray(y.transpose(0,2,3,1)[:,:,:,None,:])


def Engine(n,method,**kwargs):
    return (Alternating if isinstance(method,Pair) else First)(n,method,**kwargs)
