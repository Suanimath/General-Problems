"""GPU graphs for a single new bracket per step and a full RK4 control."""
from functools import lru_cache
from time import perf_counter_ns
import ctypes as ct
import sys
import numpy as np
from law import HERE,AXIS,NU,DT,MULTISTEP,Model,table

CUDA=HERE.parent/"climate"/"cuda"
sys.path.insert(0,str(CUDA))
from batch import Batch,cp,D,functions,maps,fft_api,checked


class Lines:
    """Four one-dimensional complex transforms per trajectory, in place."""
    def __init__(self,m,b,stream):
        self.lib=lib=fft_api()
        lib.cufftExecZ2Z.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int]
        size=(ct.c_int*1)(m)
        h=ct.c_int()
        checked(lib.cufftPlanMany(ct.byref(h),1,size,None,1,m,None,1,m,0x69,4*b))
        self.handle=h.value
        checked(lib.cufftSetStream(self.handle,stream.ptr))

    def __call__(self,x):
        checked(self.lib.cufftExecZ2Z(self.handle,x.data.ptr,x.data.ptr,-1))

    def close(self):
        if getattr(self,"handle",None):
            checked(self.lib.cufftDestroy(self.handle))
            self.handle=0

    def __del__(self):
        self.close()


def source(scheme):
    a,b=MULTISTEP["if4" if scheme=="rk4" else scheme]
    c=-np.cumsum(a[:0:-1])[::-1]
    names=[*(f"B{i}" for i in range(4)),*(f"C{i+1}" for i in range(3))]
    header="\n".join(f"constexpr double {name}={float(x):.17g};"
                   for name,x in zip(names,(*b,*c),strict=True))
    return "\n".join(((CUDA/"operators.cu").read_text(),
                (HERE.parent/"edge"/"response.cu").read_text(),header,
                (HERE/"lowcost.cu").read_text(),(HERE/"folded.cu").read_text()))


@lru_cache(None)
def compile_step(scheme):
    mod=cp.RawModule(code=source(scheme),options=("-std=c++17",))
    return {s:mod.get_function(s) for s in ("clock_begin","clock_step","clock_finish","tuned_jh",
                                            "thirds","rows","line_prep")}


class Four(Batch):
    """State in visible unfiltered units except for NGM, which uses filtered units.

    stress stores the three history arrays for the shared checkpoint routines.
    On a step-size change begin from the transferred field and restart history.
    """
    def __init__(self,src,n,p,batch,capture=True):
        self.source=src
        self.preset=p
        self.ready=False
        self.boot_graph=None
        self.restart=True
        super().__init__(n=n,model=p.base(),batch=batch,k=p.k,interval=DT[src],
                         cells=2.,nu=NU[src],axis=AXIS[src],capture=False)
        with self.stream:
            self.boot()
            self.stream.synchronize()
            if capture:
                for attr,fn in (("boot_graph",self.boot),("graph",self.regular)):
                    self.stream.begin_capture()
                    fn()
                    g=self.stream.end_capture()
                    setattr(self,attr,g)
                    g.launch(self.stream)
                    self.stream.synchronize()

    def begin(self):
        if not self.ready:
            self.kernels={**self.kernels,**compile_step(self.preset.scheme)}
            op,rows=table(self.source,self.n,self.preset)
            self.fade,self.load=op.fade,op.load
            self.co=cp.asarray(rows)
            if self.preset.mapping=="symmetric":
                if self.ring:
                    raise ValueError("symmetric velocity transform needs a visible-only model")
                idx=maps(self.n,self.m)[0]
                sig=np.ones(idx.shape)
                sig[idx>=0]=op.sigma.ravel()[idx[idx>=0]]
                self.f*=cp.asarray(sig)
            self.stress=cp.zeros((3,*self.io_shape),self.w.dtype)
            self.tmp=cp.zeros_like(self.w)
            if self.preset.folded:
                m,b=self.m,self.batch
                if m%12 or m>256:
                    raise ValueError("unsupported pruned line size")
                self.lines=cp.empty((b,4,m),self.w.dtype)
                self.totals=cp.empty((b,m),D)
                self.vertical=cp.empty((b,m//6,m,4),D)
                self.line_transform=Lines(m,b,self.stream)
                self.plans.append(self.line_transform)
            self.ready=True
        super().begin()
        self.restart=True

    def bracket(self,field,refresh):
        b,n,c,u,p,f,r=self.batch,self.n,self.code,self.u,self.p,self.nf,self.r
        if self.ring:
            if refresh:
                self.launch("analyze",b*256,c,n,u,field,self.info,self.obs)
                self.launch("gate_prep",b*p,b,c,n,u,p,self.idx,self.op,self.obs,
                            field,self.gate,self.phase)
                self.inv2(self.gate,self.vector)
                if self.preset.folded:
                    self.kernels["thirds"]((b*(self.m//12),),(384,),
                        (np.int32(self.m),self.vector,self.obs,self.lines,self.totals,self.vertical),
                        stream=self.stream)
                    self.launch("rows",b*256,self.m,self.vertical,self.totals,self.obs,self.lines)
                    self.line_transform(self.lines)
                else:
                    self.launch("gate_weight",b*256,r,self.obs,self.vector,self.weighted)
                    self.fwd2(self.weighted,self.gate)
            if self.preset.folded:
                self.launch("line_prep",b*p,b,self.m,u,p,self.idx,self.f,self.op,self.obs,
                            field,self.phase,self.lines,self.lift)
            else:
                self.launch("combined_prep",b*p,b,c,u,p,f,self.idx,self.f,self.op,self.obs,
                            field,self.phase,self.gate,self.lift)
        else:
            self.launch("base_prep",b*p*f,b,u,p,f,self.idx,self.f,field,self.lift)
        self.back(self.lift,self.real)
        self.launch("contract",b*r,b,n,r,f,self.real,self.vector,self.obs,self.physical)
        self.forward(self.physical,self.out)
        if self.model=="jh":
            self.launch("tuned_jh",b*256,u,n,D((2./self.preset.A)**1.5),field,self.info,self.obs)

    def advance(self,rk=False,refresh=True):
        b,u=self.batch,self.u
        for s in (range(4) if rk else (-1,)):
            field=self.w if s<=0 else self.tmp
            self.bracket(field,refresh)
            self.launch("clock_step",b*u,b,u,self.p,self.r,self.code,s,D(self.dt),
                        self.offset,self.out,self.phase,self.info,self.co,self.obs,field,self.w,
                        self.stress,self.tmp,self.probe,self.acc)
        self.launch("clock_finish",b*256,b,self.code,u,self.k,int(self.preset.guard),
                    D(self.fade),D(self.load),self.info,self.co,self.w,self.stress,self.obs)

    def boot(self):
        self.stress.fill(0.)
        self.launch("clock_begin",self.batch*256,self.u,self.info,self.co,self.w,self.obs)
        for _ in range(3):
            self.advance(True)
        self.advance(self.preset.scheme=="rk4")

    def regular(self):
        for i in range(4):
            self.advance(self.preset.scheme=="rk4",i%self.preset.every==0)

    def run(self,x,frames):
        if not 1<=frames<=500 or x is None and self.frames==0:
            raise ValueError("invalid block")
        if x is not None:
            self.check(x)
        with self.stream:
            if self.archive.shape[0]<frames+1:
                self.archive=cp.empty((frames+1,*self.io_shape),self.w.dtype)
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
                for _ in range(self.k//4):
                    if self.graph is None:
                        (self.boot if self.restart else self.regular)()
                    else:
                        (self.boot_graph if self.restart else self.graph).launch(self.stream)
                    self.restart=False
                self.snapshot(t)
            self.device_stop.record(self.stream)
            self.device_stop.synchronize()
            seconds=cp.cuda.get_elapsed_time(self.device_start,self.device_stop)/1.e3
            y=self.archive[:frames+1].get()
            v=self.obs.get()
            wall=(perf_counter_ns()-start)*1.e-9
            self.frames+=frames
        return y,v,dict(device_s=seconds,wall_s=wall)

    def close(self):
        self.boot_graph=None
        super().close()
