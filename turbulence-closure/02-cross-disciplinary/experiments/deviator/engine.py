"""Use the same CUDA graph, plans and error monitors with the new real features."""
from functools import lru_cache
import sys
import numpy as np
from generate import HERE,BASE,fuse,degree
from factor import features
from bounds import stress
sys.path.insert(0,str(BASE))
from contract import Model
from executor import Four,EdgeCN
from geometry import EdgeControl
from batch import cp,Z,D
import propagate


@lru_cache(None)
def kernels(n,cells,scheme,spin):
    text=fuse(propagate.source(scheme),n,cells,spin=spin)
    mod=cp.RawModule(code=text,options=("-std=c++17",))
    names="products coefficients update line_prep combined_prep clock_step"
    return {("contract" if k=="products" else k):mod.get_function(k) for k in names.split()}


class Reduced:
    """Initialize before the first step, not after the parent captured its graph."""
    def __init__(self,*a,spin=True,**kw):
        self.spin=spin
        self.cell_width=kw.get("cells",2.)
        if kw.get("edge"):
            raise ValueError("edge requires an additional contraction")
        self.custom_ready=False
        self.charges=[]
        super().__init__(*a,**kw)
        d=degree(self.model)
        expected=[(2*d+2,False),(2 if self.spin else d+2,True)]
        if self.ring:
            expected.extend([(2,False),(2,True)])
        if self.charges!=expected:
            raise ValueError(self.charges)

    def make_fft(self,f,forward):
        if len(self.charges)<2:
            d=degree(self.model)
            f=(2 if self.spin else d+2) if forward else 2*d+2
        self.charges.append((f,forward))
        return super().make_fft(f,forward)

    def begin(self):
        if not self.custom_ready:
            n,m=self.n,self.m
            d=degree(self.model)
            self.nf=2*d+2
            self.f=cp.asarray((stress.features if self.spin else features)(n,m,d,self.cell_width))
            self.lift=cp.empty((self.batch,self.nf,self.p),Z)
            self.real=cp.empty((self.batch,self.nf,self.r),D)
            count=2 if self.spin else d+2
            self.physical=cp.empty((self.batch,count,self.r),D)
            self.out=cp.empty((self.batch,count,self.p),Z)
            scheme=self.preset.scheme if hasattr(self,"preset") else "wide4"
            change=kernels(n,self.cell_width,scheme,self.spin)
            self.custom_ready=True
            # Four.begin loads a different operator set and possibly rescales f.
            super().begin()
            self.kernels={**self.kernels,**change}
        else:
            super().begin()


class Velocity(Reduced,Four):
    pass


class Standard(Reduced,EdgeCN):
    pass


class Protected(Reduced,EdgeControl):
    pass
