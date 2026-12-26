"""Profiles for the existing dealiased GPU engines, no additional FFT plans."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from batch import Batch,cp,D,HERE
from envelope import Protected
from step import Sweep
from contour import contour

EDGE=Path(__file__).resolve().parent


@lru_cache(1)
def response():
    source="\n".join(p.read_text() for p in (HERE/"operators.cu",EDGE/"response.cu"))
    m=cp.RawModule(code=source,options=("-std=c++17",))
    return {s:m.get_function(s) for s in ("boundary","tuned_jh")}


class Geometry:
    """Install fixed same-resolution coefficients once, before graph capture."""
    def __init__(self,*args,edge=False,atten=0.,jh_gain=1.,**kw):
        self.edge=edge
        self.atten=atten
        self.jh_gain=jh_gain
        self.installed=False
        super().__init__(*args,**kw)

    def begin(self):
        if not self.installed:
            self.kernels={**self.kernels,**response()}
            if self.edge:
                if self.model not in ("fast","line","balance"):
                    raise ValueError("unsupported boundary shape")
                phi,T=contour(self.n,self.n,self.atten)
                self.info[4].set(phi)
                self.info[5].set(phi)
                if self.atten:
                    if self.model!="balance":
                        raise ValueError("symmetric transformation requires zero ring")
                    self.info[3].set(T)
                    _,u=contour(self.n,self.m,self.atten)
                    # self.f [features,m,m/2+1] is shared over tracks.
                    self.f*=cp.asarray(u)
            if self.jh_gain!=1. and self.model!="jh":
                raise ValueError("only for Jansen--Held")
            self.installed=True
        super().begin()

    def launch(self,name,threads,*args):
        if name=="coefficients":
            if self.model=="jh":
                return super().launch("tuned_jh",threads,self.u,self.n,D(self.jh_gain),
                                      self.w,self.info,self.obs)
            if self.edge and self.model=="balance":
                return super().launch("boundary",threads,self.u,self.p,self.n,int(self.atten>0.),
                       D(self.nu),D(self.tail),self.w,self.info,self.offset,self.out,self.obs)
        return super().launch(name,threads,*args)


class EdgeCN(Geometry,Batch):
    pass


class EdgeSweep(Geometry,Sweep):
    pass


class EdgeControl(Geometry,Protected):
    pass
