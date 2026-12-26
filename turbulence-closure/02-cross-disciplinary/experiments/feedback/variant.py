"""Compile new single-FFT-pair kernels without editing any existing method."""
from functools import lru_cache
from time import perf_counter
import numpy as np
from storage import Inertia,Smag,table,engines,bind,RADIAL
import engine
from engine import Velocity,cp,propagate
from generate import fuse,one


def radial(code):
    code=one(code,"double z=norm2(w[b*U+j])*info[MULT*U+j]*coeff[TR_WEIGHT*U+j];",
             """double m=norm2(w[b*U+j]), mu=coeff[7*U+j];
        double z=m*info[MULT*U+j]*coeff[TR_WEIGHT*U+j];
        if(mu>0.) z*=1.+mu*m/(m+coeff[8*U+j]);""")
    code=one(code,"double E=coeff[TR_E*U+j];",
             """double mu=coeff[7*U+j];
    if(mu>0.){
        Z z=state[i];
        double m=norm2(z),eps=coeff[8*U+j];
        // Force has zero support on these modes. Include diffusion, drag
        // and the static closure in the power, but leave their exact
        // integrating factor unchanged.
        double hmu=mu*(m+2.*eps);
        double projection=z.x*v.x+z.y*v.y-coeff[9*U+j]*m;
        v=axpy(z,-projection*hmu/((m+eps)*(m+eps)+hmu*m),v);
    }
    double E=coeff[TR_E*U+j];""")
    code=one(code,"double u=bare*info[MULT*U+j]*co[TR_WEIGHT*U+j];",
             """double u=bare*info[MULT*U+j]*co[TR_WEIGHT*U+j];
        double mu=co[7*U+j];
        if(mu>0.) u*=1.+mu*bare/(bare+co[8*U+j]);""")
    return code


def smag(code):
    marker='extern "C" __global__ void tuned_jh'
    i=code.index(marker)
    j=code.index("\n}",i)
    src=code[i:j]
    src=one(src,"double t[3]={};","double t[2]={};")
    src=one(src,"; t[2]+=h*q*q;",";")
    src=one(src,"double K=.5*N,p=K*K*K;","")
    src=one(src,"scale*sqrt(t[2])/(p*p*(1.-.95/log(K)))","scale*sqrt(t[0])")
    return code[:i]+src+code[j:]


@lru_cache(6)
def kernels(n,scheme,kind):
    if kind=="radial":
        src=radial(fuse(propagate.source(scheme),n,2.,spin=True))
        names=("clock_begin","clock_step","clock_finish")
    elif kind=="strain":
        src=smag(propagate.source(scheme))
        names=("tuned_jh",)
    else:
        raise ValueError("kernel family")
    module=cp.RawModule(code=src,options=("-std=c++17",))
    return {k:module.get_function(k) for k in names}


class New(Velocity):
    def begin(self):
        fresh=not self.custom_ready
        super().begin()
        if not fresh:
            return
        p=self.preset
        if not self.spin:
            raise ValueError("compressed solver required")
        if isinstance(p,Smag):
            self.kernels.update(kernels(self.n,p.scheme,"strain"))
        elif isinstance(p,Inertia):
            op,rows=table(self.source,self.n,p)
            self.co=cp.asarray(rows)
            self.fade,self.load=op.fade,op.load
            if p.mode in RADIAL:
                self.kernels.update(kernels(self.n,p.scheme,"radial"))

    def launch(self,name,threads,*args):
        if name=="tuned_jh" and isinstance(self.preset,Smag):
            if len(args)!=6 or args[1]!=self.n or float(args[2])!=1.:
                raise ArithmeticError("JH parameter contract")
            scale=np.float64((self.preset.strength*2*np.pi/self.n)**4)
            args=(*args[:2],scale,*args[3:])
        return super().launch(name,threads,*args)


def implementation():
    old,compile_old=engines()
    with bind(engine,Velocity=New):
        custom,_=engines()

    def prepare(j,n,b):
        return (custom if isinstance(j.main,(Inertia,Smag)) else old)(j,n,b)

    def precompile(jobs):
        start=perf_counter()
        jobs=list(jobs)
        compile_old(jobs)
        if any(isinstance(j.main,Inertia) and j.main.mode in RADIAL for j in jobs):
            kernels(64,"wide4","radial")
        if any(isinstance(j.main,Smag) for j in jobs):
            kernels(64,"wide4","strain")
        return perf_counter()-start
    return prepare,precompile
