"""One new quadrature color per regular time step, with a shared gate."""
from functools import lru_cache
from time import perf_counter_ns
import numpy as np
from design import Design,N,G,layout
from emit import emit
from propagate import Four,cp
from batch import FFT,D,Z


@lru_cache(None)
def kernels(formula,width,tiles):
    text=emit(formula,width,tiles)
    mod=cp.RawModule(code=text,options=("-std=c++17",))
    names="populate stash products clock_step clock_finish"
    return {k:mod.get_function(k) for k in names.split()}


class Interlaced(Four):
    def __init__(self,src,n,p,batch,capture=True):
        if (src,n)!=("kf",N) or not isinstance(p,Design) or p.start>p.k:
            raise ValueError("requires the prescribed KF64 grid and >= one startup")
        if p.method=="line" and not p.folded:
            raise ValueError("unfolded is a cost counterfactual, not a forecast")
        self.tiled=False
        self.charges=[]
        super().__init__(src,n,p,batch,capture)
        expected=[(p.width,2*p.tiles,f) for f in (False,True)]
        if self.ring:
            expected.extend([(G,2,False),(G,2,True)])
        if self.m!=G or self.charges!=expected:
            raise ValueError("cuFFT contract")

    def make_fft(self,f,forward):
        p=self.preset
        m=self.m
        if len(self.charges)<2:
            m,f=p.width,2*p.tiles
        self.charges.append((m,f,forward))
        plan=FFT(m,self.batch*f,self.stream,forward)
        self.plans.append(plan)
        return plan

    def begin(self):
        super().begin()
        if self.tiled:
            return
        p=self.preset
        self.slots,self.route,self.phase_in,self.phase_out=map(cp.asarray,layout(p))
        self.kernels={**self.kernels,**kernels(p.formula,p.width,p.tiles)}
        self.stress=cp.zeros((len(p.coefficients[0])-1,*self.io_shape),Z)
        self.partial=cp.zeros_like(self.w)
        self.area=p.width*p.width
        self.qplane=p.width*(p.width//2+1)
        self.nb=self.batch*p.tiles
        self.lift=cp.empty((self.nb,2,self.qplane),Z)
        self.real=cp.empty((self.nb,2,self.area),D)
        self.physical=cp.empty_like(self.real)
        self.out=cp.empty_like(self.lift)
        if not self.ring:
            self.lines=cp.zeros(1,Z)
        self.tiled=True

    def update_layer(self,field):
        b,m=self.batch,self.m
        self.launch("analyze",b*256,self.code,N,self.u,field,self.info,self.obs)
        self.launch("gate_prep",b*self.p,b,self.code,N,self.u,self.p,self.idx,self.op,
                    self.obs,field,self.gate,self.phase)
        self.inv2(self.gate,self.vector)
        self.kernels["thirds"]((b*(m//12),),(384,),
              (np.int32(m),self.vector,self.obs,self.lines,self.totals,self.vertical),
              stream=self.stream)
        self.launch("rows",b*256,m,self.vertical,self.totals,self.obs,self.lines)
        self.line_transform(self.lines)

    def evaluate(self,field,color):
        self.launch("populate",self.batch*self.qplane,self.batch,self.code,color,
                    int(self.preset.aligned),self.idx,self.f,self.op,self.obs,field,
                    self.phase,self.lines,self.slots,self.phase_in,self.lift)
        self.back(self.lift,self.real)
        self.launch("products",self.nb*self.area,self.nb,N,self.area,2,
                    self.real,self.vector,self.obs,self.physical)
        self.forward(self.physical,self.out)

    def store(self,color):
        self.launch("stash",self.batch*self.u,self.batch,color,int(self.preset.aligned),
                self.route,self.phase_out,self.out,self.phase,self.partial)

    def advance(self,rk=False,t=0):
        b,u,p=self.batch,self.u,self.preset
        switching=p.mode=="alternate"
        both=p.mode=="average" or rk and switching
        color=t%2 if switching else 0
        for s in (range(4) if rk else (-1,)):
            field=self.w if s<=0 else self.tmp
            if self.ring and (rk or t%p.every==0):
                self.update_layer(field)
            if self.model=="jh":
                self.launch("tuned_jh",b*256,u,N,D((2./p.A)**1.5),field,self.info,self.obs)
            if both:
                self.evaluate(field,color)
                self.store(color)
            last=1-color if both else color
            self.evaluate(field,last)
            self.launch("clock_step",b*u,b,u,self.qplane,self.area,self.code,s,D(self.dt),
                        self.offset,self.out,self.phase,self.info,self.co,self.obs,field,self.w,
                        self.stress,self.tmp,self.probe,self.acc,last,int(p.aligned),int(both),
                        int(switching),self.route,self.phase_out,self.partial)
        self.launch("clock_finish",b*256,b,self.code,u,self.k,int(p.guard),
                    D(self.fade),D(self.load),self.info,self.co,self.w,self.stress,self.obs)

    def boot(self):
        self.stress.fill(0.)
        self.launch("clock_begin",self.batch*256,self.u,self.info,self.co,self.w,self.obs)
        for t in range(self.preset.start):
            self.advance(True,t)

    def regular(self):
        for t in range(4):
            self.advance(False,t)

    def run(self,x,frames):
        # The first graph now covers either four or eight steps.
        if not 1<=frames<=500 or x is None and self.frames==0:
            raise ValueError("invalid block")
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
                remaining=self.k
                if self.restart:
                    if self.boot_graph is None:
                        self.boot()
                    else:
                        self.boot_graph.launch(self.stream)
                    self.restart=False
                    remaining-=self.preset.start
                for _ in range(remaining//4):
                    if self.graph is None:
                        self.regular()
                    else:
                        self.graph.launch(self.stream)
                self.snapshot(t)
            self.device_stop.record(self.stream)
            self.device_stop.synchronize()
            seconds=cp.cuda.get_elapsed_time(self.device_start,self.device_stop)/1.e3
            y=self.archive[:frames+1].get()
            v=self.obs.get()
            wall=(perf_counter_ns()-start)*1.e-9
            self.frames+=frames
        return y,v,dict(device_s=seconds,wall_s=wall)
