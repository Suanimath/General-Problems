"""Two-level advection with a matched pair of spectral filters, no future data."""
from functools import lru_cache
from pathlib import Path
import sys

BASE=Path(__file__).resolve().parent
CLIM=BASE.parent/"climate"
sys.path[:0]=[str(CLIM/"cuda"),str(CLIM)]
from batch import Batch,HERE,cp,D,H
from leap import work


@lru_cache(1)
def modes():
    source="\n".join(p.read_text() for p in
                     (HERE/"operators.cu",HERE/"envelope.cu",BASE/"operators.cu"))
    mod=cp.RawModule(code=source,options=("-std=c++17",))
    return {name:mod.get_function(name) for name in
            ("screen","adjoint","march","watch","raw_start")}


class Sweep(Batch):
    """law='none' permits a direct comparison with first-round Wave."""
    def __init__(self,n,model,batch,k,interval=H,cells=2.,nu=.001,axis=1,tail=.5,
                 capture=True,reach=3.5,law="gaussian",semi=True,damp=.025,protect=True,
                 restart=0):
        if (k%4 or model not in ("fast","line","balance","jh","leith","visible","ngm6","ngm4")
                or not 0.<damp<=.05 or not 0.<reach<=16.):
            raise ValueError("unsupported sweep parameters")
        self.law={"gaussian":1,"cap":2,"none":0}[law]
        self.reach=reach
        self.semi=int(bool(semi))
        self.damp=damp
        self.protect=int(bool(protect))
        if restart<0 or restart%k:
            raise ValueError("restart must occur on a full output interval")
        self.restart=int(restart)
        self.slot=0
        self.recorded=False
        super().__init__(n,model,batch,k,interval,cells,nu,axis,tail,capture)

    def begin(self):
        if not hasattr(self,"coef"):
            self.kernels={**self.kernels,**modes()}
            self.coef=cp.empty_like(self.w)  # same memory layout as double2
        self.slot=0
        super().begin()
        if self.code in (2,3):
            self.launch("raw_start",self.batch*256,self.u,self.info,self.w,self.obs)

    def stage(self,s):
        b,n,c,u,p,f,r=self.batch,self.n,self.code,self.u,self.p,self.nf,self.r
        state=self.w
        if self.law:
            # x no longer needed after begin(); the external host input is unchanged.
            self.launch("screen",b*u,b,u,D(self.dt),D(self.reach),self.law,self.info,
                        self.w,self.obs,self.x,self.coef)
            state=self.x
        if self.ring:
            if s<=0:
                self.launch("analyze",b*256,c,n,u,state,self.info,self.obs)
                self.launch("gate_prep",b*p,b,c,n,u,p,self.idx,self.op,self.obs,
                            state,self.gate,self.phase)
                self.inv2(self.gate,self.vector)
                self.launch("gate_weight",b*256,r,self.obs,self.vector,self.weighted)
                self.fwd2(self.weighted,self.gate)
            self.launch("combined_prep",b*p,b,c,u,p,f,self.idx,self.f,self.op,self.obs,
                        state,self.phase,self.gate,self.lift)
        else:
            self.launch("base_prep",b*p*f,b,u,p,f,self.idx,self.f,state,self.lift)
        self.back(self.lift,self.real)
        self.launch("contract",b*r,b,n,r,f,self.real,self.vector,self.obs,self.physical)
        self.forward(self.physical,self.out)
        if self.law:
            self.launch("adjoint",b*u,b,u,p,self.offset,self.coef,self.out)
        if c<0 or c in (4,5):
            self.launch("coefficients",b*256,c,n,u,p,r,D(self.nu),D(self.tail),self.w,
                        self.info,self.offset,self.out,self.phase,self.obs)
        self.launch("march",b*u,b,c,s,u,p,r,D(self.dt),D(self.damp),D(self.nu),
                    self.semi,self.law,self.restart,self.offset,self.out,self.phase,self.info,self.obs,
                    self.force,self.w,self.acc,self.probe,self.coef)

    def advance(self):
        # Batch warms one step and then captures four. Start the captured graph at zero.
        if not self.recorded and self.stream.is_capturing():
            self.slot=0
            self.recorded=True
        self.stage(self.slot)
        self.slot=(self.slot+1)%4
        self.launch("watch",self.batch*256,self.code,self.u,self.k,D(self.fade),
                    D(self.load),self.info,self.w,self.obs,self.protect)
