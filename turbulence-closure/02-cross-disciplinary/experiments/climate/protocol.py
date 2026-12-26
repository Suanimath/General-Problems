"""Predeclared KF256 campaigns. No CUDA imports, safe for offline scoring."""
from dataclasses import dataclass
import numpy as np
from pilot import H

SEED=26001226
COUNT=30
KEYS=("steady64","steady32","wide64","wide32","stress64","stress32","margin64")


@dataclass(frozen=True)
class Case:
    name:str
    n:int
    cells:int
    origin:int
    horizon:int
    burn:int
    block:int
    steps:int

    @property
    def blocks(self):
        return self.horizon//self.block


@dataclass(frozen=True)
class Job:
    tag:str
    model:str
    k:int
    mode:str="cn"
    tail:float=.5
    extra:int=0


def case(key):
    if key not in KEYS:
        raise ValueError(key)
    n=int(key[-2:])
    if key.startswith(("steady","wide")):
        return Case(key,n,3 if key.startswith("wide") else 2,25,200,40,5,2*n)
    return Case(key,n,2,0,60,10,3,3*n//4 if key=="margin64" else n//2)


def schedule(c):
    step,n=c.steps,c.n
    common=("ngm6","ngm4","visible","band","jh","dynamic","sdmm2","ngmr","fast")
    if c.name.startswith("steady"):
        common+=("bare","leith","exponential","line","balance","stage","ring")
    elif c.origin==0:
        common+=("exponential","balance")
    jobs=[Job(m,m,step) for m in common]
    if c.origin!=0:
        jobs.extend((Job("quick","fast",n if n==64 else 24),
                     Job("strong_tail","fast",step,tail=.75),
                     Job("sdmm2_econ","sdmm2",step//2),
                     Job("ngmr_econ","ngmr",step*3//4)))
        if c.name=="steady64":
            jobs.extend((Job("larger","visible",step,extra=32),
                         Job("larger_fast","fast",step,extra=32)))
    else:
        jobs.extend((Job("plain","fast",step,mode="plain"),
                     Job("jh_guard","jh",step,mode="radial"),
                     Job("ngm6_guard","ngm6",step,mode="radial"),
                     Job("wave","fast",5*step,mode="wave"),
                     Job("wave_line","line",5*step,mode="wave"),
                     Job("wave_jh","jh",5*step,mode="wave"),
                     Job("wave_ngm6","ngm6",5*step,mode="wave")))
        if c.name=="stress64":
            jobs.extend((Job("jh40","jh",40),
                         Job("wave128","fast",128,mode="wave"),
                         Job("wave_line128","line",128,mode="wave")))
    if len(set(j.tag for j in jobs))!=len(jobs):
        raise ValueError("duplicate simulation")
    return {j.tag:j for j in jobs}


def order(c,b):
    if b not in range(c.blocks):
        raise ValueError("invalid block")
    seed=SEED+1000*KEYS.index(c.name)+b
    return list(map(str,np.random.default_rng(seed).permutation(list(schedule(c)))))


def units(c,j):
    """Equivalent real transforms per output interval and trajectory."""
    n=c.n+j.extra
    ref=1.5*c.n
    def F(m):
        return (m/ref)**2*np.log(m)/np.log(ref)
    small,large=F(1.5*n),F(25*n/16)
    if j.mode=="wave":
        r={"fast":6*large,"line":6*small,"jh":5*small,"ngm6":19*small}[j.model]
    elif j.model in ("fast","ring","band","stage"):
        r={"fast":29,"ring":29,"band":55,"stage":45}[j.model]*large
    else:
        r=small*{"bare":25,"visible":25,"leith":25,"jh":25,"exponential":25,
                 "ngm4":75,"ngm6":95,"line":29,"balance":25,
                 "dynamic":70,"sdmm2":180,"ngmr":120}[j.model]
    return float(r*j.k)


def primary(c):
    return "wave" if not c.origin else "fast"
