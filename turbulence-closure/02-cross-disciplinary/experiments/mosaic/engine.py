"""Single-state CUDA Graph solver for the upstream forward problem (FP32)."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
from time import perf_counter
import numpy as np
import cupy as cp
from method import geometry,step_size,VISC

F=np.float32
I=np.int32
Z=np.complex64
ROOT=Path(__file__).resolve().parent


def check(status):
    if status:
        raise RuntimeError(f"cuFFT returned status {status}")


@lru_cache(maxsize=1)
def library():
    major=cp.cuda.runtime.runtimeGetVersion()//1000
    if major not in (12,13):
        raise RuntimeError("requires CUDA 12 or 13")
    lib=ct.CDLL("libcufft.so."+str(major-1))
    p,i=ct.c_void_p,ct.c_int
    lib.cufftPlanMany.argtypes=[p,i,p,p,i,i,p,i,i,i,i]
    lib.cufftSetStream.argtypes=[i,p]
    lib.cufftDestroy.argtypes=[i]
    for fn in (lib.cufftExecC2R,lib.cufftExecR2C):
        fn.argtypes=[i,p,p]
    return lib


class Transform:
    def __init__(self,n,count,forward,stream):
        api=library()
        grid=(ct.c_int*2)(n,n)
        x,y=n*n,n*(n//2+1)
        if not forward:
            x,y=y,x
        ptr=ct.c_int()
        check(api.cufftPlanMany(ct.byref(ptr),2,grid,None,1,x,None,1,y,
                                0x2a if forward else 0x2c,count))
        self.handle=ptr.value
        check(api.cufftSetStream(self.handle,stream.ptr))
        self.fn=api.cufftExecR2C if forward else api.cufftExecC2R

    def __call__(self,x,y):
        check(self.fn(self.handle,x.data.ptr,y.data.ptr))

    def close(self):
        if getattr(self,"handle",0):
            check(library().cufftDestroy(self.handle))
            self.handle=0


@lru_cache(maxsize=1)
def kernels():
    source=(ROOT/"advance.cu").read_text()
    mod=cp.RawModule(code=source,options=("-std=c++17",))
    return {s:mod.get_function(s) for s in ("initial","lift","advection","march","velocity")}


def constant_arrays(n,method,dt,viscosity):
    m,k=method.layout(n)
    x,y,q,inv,keep,to_pad,screen,rate,force=geometry(n,method,dt,viscosity)
    ix=to_pad[keep]
    src=np.full(m*(m//2+1),-1,I)
    src[ix]=np.flatnonzero(keep)
    coeffs=np.zeros((src.size,4),F)
    for j,a in enumerate((y*inv,-x*inv,x+q*0,y+q*0)):
        coeffs[ix,j]=(screen*a)[keep]
    delta=np.expm1(-dt*rate)
    phi=-delta/rate
    weight=np.stack((delta,np.exp(-.5*dt*rate),phi,(dt-phi)/(dt*rate)),axis=-1).astype(F)
    return (src,coeffs,to_pad,(screen/(m*m)).astype(F),weight),force[0,4]


class Engine:
    """All initial-state-dependent work is in solve(), including I/O and start-up."""
    def __init__(self,n,method,frames=4,dt=None,viscosity=VISC,capture=True):
        t0=perf_counter()
        self.n=n
        self.u=u=n*(n//2+1)
        self.m,k=method.layout(n)
        self.p=p=self.m*(self.m//2+1)
        self.r=r=self.m**2
        self.cap=capture
        self.method=method
        self.frames=frames
        self.dt=step_size(n) if dt is None else dt
        self.stream=cp.cuda.Stream(non_blocking=True)
        self.events=(cp.cuda.Event(),cp.cuda.Event())
        self.calls=kernels()
        self.plans=[]
        self.graphs={}
        with self.stream:
            arrays,force=constant_arrays(n,method,self.dt,viscosity)
            self.src,self.features,self.index,self.screen,self.weight=map(cp.asarray,arrays)
            self.fx,self.fy=F(force.real),F(force.imag)
            self.input=cp.zeros((2,n,n),F)
            self.v=cp.empty((2,u),Z)
            self.w=cp.zeros(u,Z)
            self.state=[cp.zeros(u,Z) for _ in range(7)]
            self.signal=cp.empty((4,p),Z)
            self.product=cp.empty(p,Z)
            self.real=cp.empty((4,r),F)
            self.rhs=cp.empty(r,F)
            self.archive=cp.empty((frames,u),Z)
            self.out=cp.empty((frames,2,u),Z)
            self.spatial=cp.empty((frames,2,n,n),F)
            self.initial_fft=self.fft(n,2,True)
            self.back=self.fft(self.m,4,False)
            self.forward=self.fft(self.m,1,True)
            self.final_fft=self.fft(n,2*frames,False)
            # Plan work spaces and load kernels once with a zero input, without data.
            self.begin()
            self.advance(True)
            self.advance(False)
            self.archive.fill(0)
            self.finish()
            self.stream.synchronize()
            if capture:
                # One RK4 graph for the first steps. Short unroll for the fixed-step loop.
                if method.stepper=="if4":
                    self.capture("startup",1,True)
                self.capture("one",1,False)
                self.capture("ten",10,False)
                self.stream.synchronize()
        self.plan_s=perf_counter()-t0

    def fft(self,n,count,forward):
        plan=Transform(n,count,forward,self.stream)
        self.plans.append(plan)
        return plan

    def close(self):
        self.stream.synchronize()
        self.graphs.clear()
        for plan in self.plans:
            plan.close()
        self.plans.clear()

    def call(self,name,num,*args):
        self.calls[name](((num+255)//256,),(256,),tuple(I(v) if type(v) is int else v for v in args),
                         stream=self.stream)

    def begin(self):
        self.initial_fft(self.input,self.v)
        self.call("initial",self.u,self.n,self.u,self.index,self.v,self.w,*self.state[:4])

    def stage(self,mode):
        state=self.w if mode in (-1,0,4) else self.state[4]
        self.call("lift",self.p,self.p,self.src,self.features,state,self.signal)
        self.back(self.signal,self.real)
        self.call("advection",self.r,self.r,self.real,self.rhs)
        self.forward(self.rhs,self.product)
        self.call("march",self.u,self.u,mode,int(self.method.compensation),F(self.dt),
                  self.fx,self.fy,self.index,self.screen,self.weight,self.product,self.w,*self.state)

    def advance(self,startup):
        if self.method.stepper=="etd2":
            self.stage(4)
            self.stage(5)
        elif startup or self.method.stepper=="rk4":
            for mode in range(4):
                self.stage(mode)
        else:
            self.stage(-1)

    def finish(self):
        self.call("velocity",self.frames*self.u,self.n,self.u,self.frames,self.archive,self.out)
        self.final_fft(self.out,self.spatial)

    def capture(self,name,count,startup):
        self.stream.begin_capture()
        for _ in range(count):
            self.advance(startup)
        g=self.stream.end_capture()
        self.graphs[name]=g
        g.launch(self.stream)

    def solve(self,v0,steps=None,every=None):
        n=self.n
        every=round(1/self.dt) if every is None else every
        if (v0.shape!=(n,n,1,2) or v0.dtype!=F or every<1 or
                (steps is not None and steps!=self.frames*every)):
            raise ValueError("velocity shape, precision, or duration changed")
        x=np.ascontiguousarray(v0[:,:,0,:].transpose(2,0,1))
        with self.stream:
            start,stop=self.events
            start.record(self.stream)
            self.input.set(x)
            self.begin()
            left=3 if self.method.stepper=="if4" else 0
            for i in range(self.frames):
                boot=min(left,every)
                left-=boot
                if self.cap:
                    for _ in range(boot):
                        self.graphs["startup"].launch(self.stream)
                    ten,one=divmod(every-boot,10)
                    for _ in range(ten):
                        self.graphs["ten"].launch(self.stream)
                    for _ in range(one):
                        self.graphs["one"].launch(self.stream)
                else:
                    for j in range(every):
                        self.advance(j<boot)
                cp.copyto(self.archive[i],self.w)
            self.finish()
            out=self.spatial.get()
            stop.record(self.stream)
            stop.synchronize()
            self.device_s=cp.cuda.get_elapsed_time(start,stop)/1.e3
        return np.ascontiguousarray(out.transpose(0,2,3,1)[:,:,:,None,:])
