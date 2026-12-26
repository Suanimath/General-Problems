"""A step costs one spatial RHS. The ring is refreshed once in four steps."""
from functools import lru_cache
from batch import Batch,HERE,D,cp,work as base_work
from envelope import extra


def work(model,n):
    return base_work(model,n)/5 if model not in ("fast","line") else base_work(model,n)*6/29


@lru_cache(1)
def leap():
    code="\n".join((HERE/p).read_text() for p in ("operators.cu","leap.cu"))
    return cp.RawModule(code=code,options=("-std=c++17",)).get_function("leap")


class Wave(Batch):
    def __init__(self,n,model,batch,k,*args,damp=.05,speed=4.,protect=True,**kw):
        if k%4 or model not in ("fast","line","balance","jh","leith","visible","ngm6","ngm4"):
            raise ValueError("unsupported leapfrog model or step schedule")
        if not 0.<damp<1. or speed<0.:
            raise ValueError("unsupported RAW filter")
        self.slot=0
        self.damp=damp
        self.speed=speed
        self.protect=protect
        super().__init__(n,model,batch,k,*args,**kw)

    def begin(self):
        self.kernels={**self.kernels,"leap":leap(),**extra()}
        self.slot=0
        super().begin()
        if self.protect and self.code in (2,3):
            self.launch("raw_start",self.batch*256,self.u,self.info,self.w,self.obs)

    def launch(self,name,threads,*args):
        if name=="update":
            # The capture constructor first calls one warm-up step, then
            # records four. Reset its phase inside the constructor in advance().
            args=(*args[:6],D(self.dt),*args[7:],D(self.damp),D(self.speed),D(self.nu))
            name="leap"
        super().launch(name,threads,*args)

    def advance(self):
        if self.slot==1 and self.stream.is_capturing() and not hasattr(self,"recording"):
            self.slot=0
            self.recording=True
        self.stage(self.slot)
        self.slot=(self.slot+1)%4
        if self.protect:
            self.launch("check_step",self.batch*256,self.code,self.u,self.k,D(self.fade),
                        D(self.load),self.info,self.w,self.obs,0)
        else:
            self.launch("finish",self.batch*256,max(0,self.code),self.u,self.k,D(self.fade),
                        D(self.load),self.info,self.w,self.obs)
