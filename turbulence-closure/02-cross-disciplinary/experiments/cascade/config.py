"""Fixed development settings and time ledger. The winning group is always ladder."""
from dataclasses import dataclass,replace
from functools import lru_cache
from contextlib import contextmanager
from numbers import Integral
import sys
import numpy as np
from line_model import VISCOSITY
from diagnose_tail import digest,read,save,HERE

ROOT=HERE.parent
DEV=ROOT/"deviator"
TRANSPORT=ROOT/"transport"
RESERVE=ROOT/"reserve"
sys.path.insert(0,str(DEV))
import roster as previous
from roster import Route,common,units,SEED,Entrant
from experiment import bind,engines
import law
from law import DT,NU,grid,Model
from cohort import write_j
import panel

FIT=HERE/"fit"
TUNE=HERE/"tuning"
T=499
COUNT=50
RUN=common.Group("next50","kf","train",64,0,COUNT,T,99)
if RUN not in common.GROUPS:
    common.GROUPS+=(RUN,)
if common.GROUPS.index(RUN)!=4:
    raise ValueError("unexpected prediction order")
BUDGET=(6*((285*T+1)//2)+2*T+2)*(64/96)**2*np.log(64.)/np.log(96.)
GROUPS=("ladder","jh","ngm6","line")
RNG=2026122701


@dataclass(frozen=True)
class Cascade(Model):
    profile:str="paired"

    def __post_init__(self):
        super().__post_init__()
        if (self.method!="flux" or self.profile not in ("paired","outward")
              or self.mapping!="clock" or self.scheme!="wide4" or self.rate!=1.):
            raise ValueError("unknown exterior response")


@lru_cache(12)
def coefficients(src,n,key):
    rows=[r for r in read(FIT/"coarse.csv") if r["src"]==src and int(r["n"])==n]
    if [int(r["j"]) for r in rows]!=list(range(n//2)):
        raise ValueError("incomplete spectral impedance")
    vec=np.array([float(r[key]) for r in rows])
    if not np.isfinite(vec).all() or vec[0] or vec.min()<-.05:
        raise ArithmeticError("non-dissipative split")
    vec.flags.writeable=False
    return vec


original=law.split


def adapted(src,n,p):
    if not isinstance(p,Cascade):
        return original(src,n,p)
    if VISCOSITY[src]!=NU[src]:
        raise ArithmeticError("wrong viscosity")
    x,y,q=grid(n)[:3]
    a=np.rint(np.maximum(x,abs(y))).astype(int)
    mask=(a>0)&(a<n//2)
    d=np.zeros_like(q)
    d[mask]=coefficients(src,n,p.profile)[a[mask]]
    return np.ones_like(q),d


@contextmanager
def physical():
    with bind(law,split=adapted):
        yield


@dataclass(frozen=True)
class Multi(Route):
    """Compressed per-stage contractions with an integral prefix rate at H=0..6."""
    multiple:int=4

    def __post_init__(self):
        if (not isinstance(self.main,Model) or self.src!="kf" or self.baseline or
              not self.compressed or not isinstance(self.multiple,Integral)
              or not 2<=self.multiple<=10 or self.early!=replace(self.main,
                      k=self.multiple*self.k,cap=.088) or self.main.scheme!="wide4"):
            raise ValueError("bad multi-rate plan")
        # Check the old channel, tag and model constraints independently of the modified ratio.
        Route(self.tag,self.src,self.main,replace(self.early,k=2*self.k),None,
              self.compressed,self.channels)

    def rate(self,t):
        return self.k*(self.multiple if t<self.pulse else 1)

    def steps(self,t):
        return self.k*(t+min(t,self.pulse)*(self.multiple-1))

    def first_time(self,step):
        if not step:
            return None
        if step<0:
            raise ValueError("invalid step")
        edge=self.steps(self.pulse)
        return DT[self.src]*(min(step,edge)/(self.multiple*self.k)+max(0,step-edge)/self.k)


def proposed(tag,p,m):
    return Multi(tag,"kf",p,replace(p,k=p.k*m,cap=.088),None,True,units(p.base(),True),m)


def tag(key,k,s,value=1.):
    return f"{key}_{k}_{round(1000*s)}_{round(100*value)}"


def options():
    jobs=[]
    for k,m in ((48,6),(56,5),(64,4),(72,4),(80,4)):
        for s in (.115,.130,.145,.165,.180):
            jobs.append(proposed(tag("ladder",k,s),Cascade("flux",k,s,scheme="wide4"),m))
        if k<56:
            continue
        for s in (.130,.145,.165):
            for A in (1.12,1.35,1.63,2.,2.5):
                jobs.append(proposed(tag("jh",k,s,A),Model("jh",k,s,scheme="wide4",A=A),m))
            if k<=72:
                for r in (1.,1.5,2.):
                    p=Model("line",k,s,rate=r,every=4,scheme="wide4",folded=True)
                    jobs.append(proposed(tag("line",k,s,r),p,m))
    for k,m in ((24,10),(28,9),(32,8)):
        for s in (.115,.130,.145,.165):
            jobs.append(proposed(tag("ngm6",k,s),Model("ngm6",k,s,scheme="wide4"),m))
    if len(jobs)!=124 or len(set(j.tag for j in jobs))!=len(jobs):
        raise ArithmeticError("unexpected screening grid")
    np.random.default_rng(RNG).shuffle(jobs)
    return {j.tag:j for j in jobs}


def family(j):
    return "ladder" if isinstance(j.main,Cascade) else j.main.method


FALLBACK=dict(ladder=tag("ladder",80,.145),jh=tag("jh",80,.145,1.63),
              ngm6=tag("ngm6",32,.145),line=tag("line",72,.145,1.5))


def choose(rows):
    choices={}
    for key in GROUPS:
        available=[v for v in rows if v["family"]==key and v["complete"] and v["within"]]
        if not available:
            choices[key]=dict(tag=FALLBACK[key],passed=False)
            continue
        flags=lambda v:(v["requests"]!=0,v["first"]>.35)
        minflags=min(map(flags,available))
        eligible=[v for v in available if flags(v)==minflags]
        cap=min(v["loss"] for v in eligible)+.002
        best=min([v for v in eligible if v["loss"]<=cap],
                 key=lambda v:(v["work"],v["loss"],v["tag"]))
        choices[key]=dict(tag=best["tag"],passed=True)
    return choices
