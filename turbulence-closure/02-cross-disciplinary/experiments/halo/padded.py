"""Right-hand side and integration for an augmented but equally packed spectrum."""
from functools import lru_cache
import numpy as np
from lattice import HERE,ROOT,Memory,pack,table
from propagate import Four,cp,source
from batch import Z,D


def one(source,before,after):
    if source.count(before)!=1:
        raise ValueError("incompatible base kernels")
    return source.replace(before,after)


def emit(n):
    # Do not use kx=j%(K+1) for a packed hidden state. Fetch the true
    # wavenumber from the quadrature address before the stress contraction.
    m=3*n//2
    spin=(ROOT/"deviator"/"spin.cu").read_text()
    spin=one(spin,"int xi=j%(NGRID/2+1),yi=j/(NGRID/2+1);",
                  "int xi=off%(NGRID/2+1),yi=off/(NGRID/2+1);")
    code=source("wide4")
    start="__device__ inline Z crop("
    code=one(code,start,f"constexpr int NGRID={m};\n"+spin+"\n"+start)
    code=one(code,"times(spectrum[b*P+off],1./R)",
                  "times(assemble(code,j,b,P,off,spectrum),1./R)")
    code=one(code,"if(raw(code)) z=times(z,1./info[FILTER*U+j]);",
             "if(raw(code)) z=info[FILTER*U+j]>0.?times(z,1./info[FILTER*U+j]):Z{};")
    return code


@lru_cache(2)
def kernels(n):
    mod=cp.RawModule(code=emit(n),options=("-std=c++17",))
    names="begin_state products clock_begin clock_step clock_finish tuned_jh"
    return {("contract" if k=="products" else k):mod.get_function(k) for k in names.split()}


class Packed(Four):
    def __init__(self,src,n,p,batch,capture=True):
        if not isinstance(p,Memory):
            raise ValueError("wrong model")
        self.charges=[]
        super().__init__(src,n,p,batch,capture)
        if self.charges!=[(2,False),(2,True)] or self.ring or self.nf!=2:
            raise ValueError("wrong transform plan")

    def make_fft(self,f,forward):
        self.charges.append((2,forward))
        return super().make_fft(2,forward)

    def begin(self):
        if not self.ready:
            z=pack(self.n,self.preset.subset)
            info,co,self.fade,self.load=table(self.source,self.n,self.preset)
            self.kernels={**self.kernels,**kernels(self.n)}
            self.idx,self.offset,self.info,self.co=map(cp.asarray,(z.push,z.pull,info,co))
            self.nf=2
            self.f=cp.ascontiguousarray(self.f[:2])
            self.lift=cp.empty((self.batch,2,self.p),Z)
            self.real=cp.empty((self.batch,2,self.r),D)
            self.physical=cp.empty_like(self.real)
            self.out=cp.empty_like(self.lift)
            self.stress=cp.zeros((3,*self.io_shape),Z)
            self.tmp=cp.zeros_like(self.w)
            self.ready=True
        super().begin()

    def rhs_packed(self,x,custom=None):
        """Validation only. Read the physical projected bracket, including hidden modes."""
        with self.stream:
            self.x.set(x)
            self.begin()
            if custom is not None:
                self.w.set(custom)
            self.bracket(self.w,True)
            o=self.out.get()
        z=pack(self.n,self.preset.subset)
        v=o.reshape(self.batch,2,z.pad,z.pad//2+1)
        a,b=z.gather(v).transpose(1,0,2,3)
        x,y=z.x,z.y
        return (x*y*a+(y*y-x*x)*b)/self.r
