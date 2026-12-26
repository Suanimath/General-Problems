"""Budget and projection for dissimilar spatial discretizations, no device dependencies."""
from dataclasses import dataclass, asdict, replace
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
RESERVE=HERE.parent/"reserve"
sys.path[:0]=[str(RESERVE),str(HERE.parent)]
from cohort import common,C as CONTROL,ROOT as SOURCE
from contract import Group, Entrant, Model, Trial, array_id, digest, read, save
from schedule import H
from learned import checkpoint as weights

SEED=2026122650
OPERATIONS=64**2*9*(2*64+5*64*64+64*120)
PRICE=(64/96)**2*np.log(64.)/np.log(96.)
STABILITY=10000.
BATCH=30


@dataclass(frozen=True)
class Contest(Group):
    bits:int=32

    def blocks(self):
        # Exactly the six-frame prefix, then alternate whole even boundaries.
        return [(0,6)]+[(i,min(10,self.horizon-i)) for i in range(6,self.horizon,10)]

    def __post_init__(self):
        if (self.src!="kf" or self.n!=64 or self.cells!=2 or self.count!=30 or
            self.bits not in (32,64) or self.horizon<=6 or
            not 0<=self.burn<self.horizon or (self.horizon-self.burn)%2):
            raise ValueError("incorrect comparison group")


STABLE=Contest("stationary","kf","test",64,0,BATCH,200,40,origin=25)
FULL=Contest("reserve","kf","train",64,0,BATCH,499,99)
CONFIGS=(STABLE,FULL,replace(STABLE,name="stationary64",bits=64),
         replace(FULL,name="reserve64",bits=64))
CASES={c.name:c for c in CONFIGS}


def step_count(t):
    return (285*t+1)//2


def order(c,jobs,b):
    return list(map(str,np.random.default_rng(SEED+CONFIGS.index(c)*1000+b)
                    .permutation(list(jobs))))


@dataclass(frozen=True)
class Interpolation:
    tag:str="li"
    pulse:int=0
    k:float=142.5
    src:str="kf"
    family:str="interpolation"
    main:None=None

    def steps(self,t):
        return step_count(t)

    def first_time(self,f):
        return weights.DT*f if f else None

    def rate(self,t):
        return self.k

    def charge(self,n,t,size):
        """Even when ALL learned convolutions are assigned zero price."""
        if n!=64 or t<0 or size<=0:
            raise ValueError("invalid configuration")
        return float((6*(step_count(t+size)-step_count(t))+2*size+2*(t==0))*PRICE)

    def work(self,n,horizon):
        return self.charge(n,0,horizon)


def cheap(tag,k,cap,rate,guard=True):
    p=Model("line",k,cap,rate=rate,guard=guard,scheme="wide4",every=4,folded=True)
    return Entrant(tag,"kf",p,replace(p,k=2*k,cap=.088))


def check_rate():
    if abs(H-142.5*weights.DT)>4.e-15 or OPERATIONS!=1042808832:
        raise ArithmeticError("learned model or time units changed")


def canonical(x):
    """Project real-axis round-off only. No perturbation of interior frequencies."""
    a=np.array(x,dtype="<c16",copy=True,order="C")
    if a.shape[-2:]!=(64,33) or not np.isfinite(a).all():
        raise ArithmeticError("non-finite reported frame")
    delta=0.
    for col in (0,32):
        y=a[...,col]
        mid=.5*(y+y[...,(-np.arange(64))%64].conj())
        delta=max(delta,float(np.max(abs(y-mid))))
        y[:]=mid
    if delta>5.e-5 or a[...,32,:].any() or a[...,32].any() or a[...,0,0].any():
        raise ArithmeticError("unexpected output convention")
    return a,delta


def physical_check(peak,invalid):
    """Conservative Parseval certificate for every finite-speed trajectory."""
    vel=np.asarray(peak,dtype=float)
    ok=np.asarray(invalid)==0
    if (not np.all(np.isfinite(vel[ok])) or np.any(vel[ok]<0) or
            np.any(14.*np.sqrt(vel[ok])>STABILITY)):
        raise ArithmeticError("coarse spectral bound requires a direct check")
    return np.where(ok,14.*np.sqrt(np.maximum(vel,0.)),np.nan)


def budget(c,j):
    return j.work(c.n,c.horizon)*c.count


def describe(c,jobs,main):
    return dict(group=asdict(c),seed=SEED,primary=main,reference="li",
                comparators=["li","jh","ngm6","lean","small"],
                detail=["micro","lean","li","small","micro_free"],
                jobs=[asdict(r) for r in jobs.values()],
                learned_file=weights.SHA,learned_step=weights.DT,
                nominal_mac=OPERATIONS,mac_total=OPERATIONS*step_count(c.horizon)*c.count,
                learned_steps=step_count(c.horizon),precision=c.bits)


check_rate()
