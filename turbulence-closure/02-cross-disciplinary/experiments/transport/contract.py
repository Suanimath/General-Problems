"""Static specification for all single-bracket trials. Import with or without CUDA."""
from dataclasses import asdict,dataclass,replace
import json
import sys
import numpy as np
from law import HERE,SOURCES,DT,Model
SWEEP=HERE.parent/"sweep"
HIGH=HERE.parent/"high_re"
sys.path[:0]=[str(SWEEP),str(HIGH)]
from schedule import Trial
from run_kf import array_id,digest,read,save

SEED=2026122611


@dataclass(frozen=True)
class Group:
    name: str
    src: str
    split: str
    n: int
    first: int
    count: int
    horizon: int
    burn: int
    cells: int=2
    origin: int=0

    def ids(self):
        return range(self.first,self.first+self.count)

    def blocks(self):
        # Prefix transition at 6 and regular 5-frame blocks; no remainder loss.
        if self.src=="case1":
            return [(i,5) for i in range(0,self.horizon,5)]
        return [(0,3),(3,3)]+[(i,min(self.horizon-i,5)) for i in range(6,self.horizon,5)]


GROUPS=(
    Group("extended","kf","validate",64,1,39,241,61),
    Group("whole","kf","test",64,0,30,499,99),
    Group("viscous","case1","test",128,0,20,200,100),
)
KEYS={g.name:g for g in GROUPS}


@dataclass(frozen=True)
class Entrant:
    tag: str
    src: str
    main: Model|None=None
    early: Model|None=None
    baseline: Trial|None=None

    def __post_init__(self):
        if (self.src not in SOURCES or not self.tag.isascii() or not self.tag.isidentifier()
                or self.tag=="public" or (self.main is None)==(self.baseline is None)):
            raise ValueError("invalid entrant")
        if self.baseline and (self.tag!=self.baseline.tag or self.early
             or self.baseline.pulse not in (0,6)
             or self.src=="case1" and (self.baseline.family!="cn" or self.baseline.pulse
                 or self.baseline.model not in ("jh","ngm6","ngm4","visible","band","leith",
                      "line","fast","balance","exponential"))):
            raise ValueError("invalid baseline")
        if self.early and (self.src!="kf" or self.early!=replace(self.main,
                                      k=2*self.main.k,cap=self.early.cap)):
            raise ValueError("only 2x fixed prefix is supported")

    @property
    def family(self):
        return self.baseline.family if self.baseline else "transport"

    @property
    def k(self):
        return self.baseline.k if self.baseline else self.main.k

    @property
    def pulse(self):
        return self.baseline.pulse if self.baseline else 6 if self.early else 0

    def rate(self,t):
        return (2 if t<self.pulse else 1)*self.k

    def steps(self,t):
        return (t+min(t,self.pulse))*self.k

    def first_time(self,f):
        if not f:
            return None
        if not 0<f:
            raise ValueError("invalid first step")
        initial=self.steps(self.pulse)
        return DT[self.src]*(min(f,initial)/(2*self.k)+max(0,f-initial)/self.k)

    def work(self,n,t):
        if self.baseline:
            return self.baseline.work(n,t)
        prefix=self.early.fft_count(n,min(t,self.pulse)) if self.early else 0.
        return prefix+self.main.fft_count(n,max(0,t-self.pulse))

    def charge(self,n,t,size):
        return self.work(n,t+size)-self.work(n,t)


def restore_spec(v):
    make=lambda kind,t:None if not v[t] else kind(**v[t])
    j=Entrant(v["tag"],v["src"],make(Model,"main"),make(Model,"early"),
              make(Trial,"baseline"))
    if asdict(j)!=v:
        raise ValueError("specification mismatch")
    return j


def order(c,jobs,b):
    if not 0<=b<len(c.blocks()):
        raise ValueError("invalid time block")
    rng=np.random.default_rng(SEED+1000*GROUPS.index(c)+b)
    return list(map(str,rng.permutation(list(jobs))))


def file(c):
    return HERE/"locked"/(c.name+".json")


def participants(c):
    v=json.loads(file(c).read_text())
    if (v["group"]!=asdict(c) or v["seed"]!=SEED or v["comparators"][:2]!=["ngm6","jh"]
            or c.burn<0 or (c.horizon-c.burn)%2):
        raise ValueError("contract changed")
    jobs={e["tag"]:restore_spec(e) for e in v["jobs"]}
    if (len(jobs)!=len(v["jobs"]) or v["primary"] in v["comparators"] or
            not {v["primary"],"band",*v["comparators"],*v["detail"]}<=jobs.keys() or
            v["primary"] not in v["detail"] or
            any(j.src!=c.src or j.pulse not in {0,6} for j in jobs.values())):
        raise ValueError("incorrect roster")
    return jobs,v
