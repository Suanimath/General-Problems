"""Effective enstrophy capacity from a passive continuation of the unresolved modes."""
from dataclasses import dataclass,replace
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BASE=ROOT/"cascade"
sys.path.insert(0,str(BASE))
from config import (Cascade,Multi,proposed,bind,physical,engines,coefficients,
                    Model,DT,NU,grid,FIT,RUN,common,read,digest,write_j,law)
from line_model import build
from roster_tail import plan as previous,LOCK as PARENT,equiv

RADIAL=("radial","remainder")
MASS=("mass","merged")


@dataclass(frozen=True)
class Inertia(Cascade):
    mode:str="radial"
    fraction:float=.25
    magnitude:float=1.

    def __post_init__(self):
        super().__post_init__()
        if (self.mode not in (*RADIAL,*MASS) or self.profile!="paired" or
            not 0.<self.fraction<=20. or not 0.<self.magnitude<=2.):
            raise ValueError("invalid response")


@dataclass(frozen=True)
class Smag(Model):
    strength:float=.22

    def __post_init__(self):
        super().__post_init__()
        if (self.method!="jh" or self.A!=2. or self.scheme!="wide4" or
            self.mapping!="clock" or not .12<=self.strength<=.4):
            raise ValueError("invalid JHS settings")


def moments(chain):
    """For fixed drag, derivatives of the continued fraction at s=0."""
    y,_,lo,hi,end=chain.exact()
    def calc(n):
        Y=C=M=0.
        for j in range(n-1,chain.K-2,-1):
            g=chain.g(j)
            a=chain.load(j+1)+Y
            b=.5*(j+1)+C
            r=g/(g+a)
            Y,C,M=r*a,r*r*b,r*r*(M+b*b/(g+a))
        return np.array((Y,C,M))
    values=calc(2*end)
    if (not np.allclose(calc(3*end),values,rtol=2.e-12,atol=0.)
          or not np.isclose(y,values[0],rtol=2.e-12,atol=0.) or
          np.any(values<=0) or not np.isfinite(values).all()):
        raise ArithmeticError("inconsistent admittance")
    return tuple(values)


def estimate(power,action,nu):
    fitted,coef,_=build(power,action,nu)
    y,c,m=moments(fitted.shells)
    K=len(power)
    # 8j includes both signs. The spectrum is unfiltered here.
    average=power.sum(axis=1)/(8*np.maximum(1,np.arange(K)))
    capacity=2*c/y*coef["outward"]
    if (np.any(capacity<0) or np.any(capacity[:3*K//4]) or np.any(average[capacity>0]<=0)
             or not capacity[-1]>0):
        raise ArithmeticError("unsupported or empty tail response")
    return average,capacity,(y,c,m),coef


@lru_cache(None)
def data(src,n):
    if (src,n) not in (("kf",64),("case1",128)):
        raise ValueError("no validated coarse fit")
    with np.load(FIT/"moments.npz",allow_pickle=False) as z:
        args=z[src+"_power"],z[src+"_action"],NU[src]
    average,mass,constants,d=estimate(*args)
    for key,vec in d.items():
        if not np.allclose(vec,coefficients(src,n,key),atol=1.e-13,rtol=1.e-12):
            raise ValueError("unexpected calibration")
    return average,mass


def response(n,p,r,average,mass):
    x,y,q=grid(n)[:3]
    j=np.rint(np.maximum(x,abs(y))).astype(np.int32)
    m=(j>0)&(j<n//2)
    eps=np.ones_like(q)
    mu=np.zeros_like(q)
    mu[m]=mass[j[m]]*p.magnitude
    active=mu>0
    eps[active]=average[j[active]]*p.fraction
    if p.mode=="remainder":
        mu=np.maximum(0.,(1.+mu)*r-1.)
    if np.any(eps<=0) or not np.isfinite(eps+mu).all():
        raise ValueError("nonregular capacity")
    return mu,eps


def assemble(src,n,p,op,average,mass):
    """Construct new Lawson and envelope factors without changing the FFT basis."""
    mu,eps=response(n,p,op.clock,average,mass)
    if np.any(mu[op.force!=0]) or not np.array_equal(op.gain,op.clock):
        raise ValueError("unexpected forcing/gain")
    h=DT[src]/p.k
    x,y,q=grid(n)[:3]
    mask=(q>0)&(np.maximum(x,abs(y))<n//2)
    if p.mode in MASS:
        rate=op.clock/(1.+mu) if p.mode=="mass" else np.minimum(op.clock,1./(1.+mu))
        op=replace(op,clock=rate,gain=rate,decay=(rate/op.clock)*op.decay,guard=1./rate)
        mu=np.zeros_like(q)
    floor=float(np.min((op.decay/(1.+mu))[mask]))
    if not floor>0:
        raise ValueError("nondissipative envelope")
    # All affected modes are outside forcing support.
    amp=np.sqrt(np.sum(op.guard*op.force**2*(1.+(x>0))))
    op=replace(op,fade=np.exp(-floor*h),load=-np.expm1(-floor*h)*amp/floor)
    rows=np.stack((np.exp(-h*op.decay),np.exp(-.5*h*op.decay),
               -np.expm1(-h*op.decay)*op.force/op.decay,
               op.gain,op.shift,op.clock,op.guard,mu,eps,op.decay))
    return op,np.ascontiguousarray(rows)


def table(src,n,p):
    op,rows=law.table(src,n,p)
    if not isinstance(p,Inertia):
        return op,rows
    return assemble(src,n,p,op,*data(src,n))


def correct(w,full_rhs,mu,eps):
    """CPU reference via orthogonal projection onto the constraint on d|W|²/dt."""
    m=abs(w)**2
    coeff=mu*(1.-(eps/(m+eps))**2)
    rate=np.divide((w.conj()*full_rhs).real,m,out=np.zeros_like(m),where=m>0.)
    return full_rhs-w*(rate*coeff/(1.+coeff))


def energy(m,mu,eps):
    return m*(1.+mu*m/(m+eps))


def jhs_amplitude(a,K=32,B=.95):
    return 1./np.pi*(a/2.)**(-.375)*(2.*np.sqrt(np.log(K))*(1.-B/np.log(K)))**(-.25)


def choose():
    old,_=previous()
    p=old["ladder"].main
    m=old["ladder"].multiple
    jobs={k:old[k] for k in ("ladder","low_line","low_jh","low_ngm6","eki","square",
          "twin_jh","twin_jh163","twin_ngm6","band","ngm6","jh","flux","vector",
          "strip","clock_edge","visible","micro","ladder_free")}
    def add(tag,model):
        if tag in jobs:
            raise ValueError("duplicate")
        jobs[tag]=proposed(tag,model,m)
    for name,cs in (("jhs22",.22),("jhs215",.215),("jhs2",jhs_amplitude(2.)),
                    ("jhs163",jhs_amplitude(1.63)),("jhs22_free",.22),
                    ("jhs24",.24),("jhs19",.19),("jhs21",.21),("jhs23",.23)):
        add(name,Smag("jh",p.k,p.cap,scheme="wide4",strength=cs,guard=name!="jhs22_free"))
    def storage(k,**kw):
        return Inertia("flux",k,p.cap,scheme="wide4",**kw)
    for mode in (*RADIAL,*MASS):
        add(mode,storage(p.k,mode=mode))
    add("radial_free",storage(p.k,guard=False))
    add("radial_soft",storage(p.k,fraction=1.))
    add("radial_hard",storage(p.k,fraction=.0625))
    add("radial_half",storage(p.k,magnitude=.5))
    add("radial_quick",storage(p.k-4))
    add("eki_free",replace(jobs["eki"].main,guard=False))
    for name,coef in (("jhl33",.33),("jhl35",.35)):
        add(name,replace(jobs["twin_jh"].main,A=equiv(coef)))
    if len(jobs)!=40 or not all(k==v.tag for k,v in jobs.items()):
        raise ValueError("roster count")
    return jobs
