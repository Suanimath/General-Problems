"""Dissipation and stability controls, without changing the locked GPU kernels."""
from functools import lru_cache
from batch import Batch,cp,D,HERE,METHODS


@lru_cache(1)
def extra():
    code="\n".join((HERE/p).read_text() for p in ("operators.cu","envelope.cu"))
    mod=cp.RawModule(code=code,options=("-std=c++17",))
    return {m:mod.get_function(m) for m in ("check_step","raw_start")}


class Protected(Batch):
    """shared envelope for ablations and strong baselines, including filtered NGM."""
    def __init__(self,*args,protect,**kw):
        if protect not in ("plain","radial","spectral"):
            raise ValueError(protect)
        self.protect=protect
        super().__init__(*args,**kw)

    def begin(self):
        self.kernels={**self.kernels,**extra()}
        super().begin()
        if self.code in (1,2,3) and self.protect!="plain":
            self.launch("raw_start",self.batch*256,self.u,self.info,self.w,self.obs)

    def advance(self):
        for s in range(5):
            self.stage(s)
        if self.protect=="plain":
            if self.code not in (-3,-4,-5,-6):
                raise ValueError("plain disables the envelope of double-balance models")
            self.launch("finish",self.batch*256,0,self.u,self.k,D(self.fade),D(self.load),
                        self.info,self.w,self.obs)
        else:
            if self.code==6:
                raise ValueError("exponential filter handled by the original driver")
            self.launch("check_step",self.batch*256,self.code,self.u,self.k,D(self.fade),
                        D(self.load),self.info,self.w,self.obs,int(self.protect=="spectral"))
