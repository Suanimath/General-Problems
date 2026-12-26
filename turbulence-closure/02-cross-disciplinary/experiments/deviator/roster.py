"""Fixed matched-cost study. No accelerator stack, trajectories or scoring on import."""
from argparse import ArgumentParser
from dataclasses import asdict,dataclass,replace
import json
import sys
from generate import HERE,BASE,degree,price,classic_price,units

RESERVE=HERE.parent/"reserve"
sys.path.insert(0,str(RESERVE))
from cohort import common,C,authorized,digest,LOCK as INPUT_PLAN
from proposals import alias
from contract import Entrant,Model,SEED

LOCK=HERE/"locked"/"reserve.json"
MAIN="vector"


@dataclass(frozen=True)
class Route(Entrant):
    compressed: bool=True
    channels: int=4

    @property
    def operator(self):
        return self.main.base() if self.main else self.baseline.model

    @property
    def spin(self):
        return self.compressed and self.channels==units(self.operator,True)

    def __post_init__(self):
        super().__post_init__()
        if self.compressed:
            if self.baseline and (self.baseline.family not in ("cn","guard") or self.baseline.edge):
                raise ValueError("unsupported discrete model")
            if self.channels!=units(self.operator,self.spin):
                raise ValueError("invalid compression")
        elif self.channels:
            raise ValueError("uncompressed model must report zero replacement channels")

    def work(self,n,t):
        if not self.compressed:
            return super().work(n,t)
        if self.baseline:
            return self.steps(t)*classic_price(self.operator,n,self.spin)
        head=price(self.early,n,min(t,self.pulse),self.spin) if self.early else 0.
        return head+price(self.main,n,max(0,t-self.pulse),self.spin)


def configure(base):
    jobs={}
    def add(tag,src=None,mode="spin"):
        j=alias(base[src or tag],tag)
        on=mode!="original"
        code=units(j.main.base() if j.main else j.baseline.model,mode=="spin") if on else 0
        jobs[tag]=Route(tag,j.src,j.main,j.early,j.baseline,on,code)
    for tag in ("ngm6","jh","ngm4","fast"):
        add(tag)
    add(MAIN,"lean")
    add("vector_free","lean_free")
    add("vector_every","lean_every")
    for tag in ("ngm6_guard","jh_guard","ngm6_safe","jh_safe","jh135_head",
                "tuned_guard_jh","tuned_clock_jh","jh_tuned_twin_clock",
                "clock_ngm6","strip","drift"):
        add(tag)
    for m in ("ngm4","ngm6"):
        add(m+"_mixed",m,"mixed")
    for tag,m in (("lean","lean"),("old_ngm6","ngm6"),("old_jh","jh"),("band","band")):
        add(tag,m,"original")
    if len(jobs)!=24 or list(jobs)[:2]!=["ngm6","jh"]:
        raise ValueError("wrong roster")
    return jobs


def plan(write=False):
    base,_=authorized()
    jobs=configure(base)
    cfg=dict(group=asdict(C),seed=SEED,jobs=[asdict(v) for v in jobs.values()],
             primary=MAIN,comparators=[k for k in jobs if k!=MAIN],
             detail=[MAIN,"lean","ngm6","jh","ngm6_mixed","strip","drift","tuned_clock_jh"],
             input_plan=digest(INPUT_PLAN))
    s=json.dumps(cfg,indent=2,allow_nan=False)+"\n"
    if write and not LOCK.exists():
        LOCK.parent.mkdir(exist_ok=True)
        with LOCK.open("x") as f:
            f.write(s)
    if s!=LOCK.read_text():
        raise ValueError("selection changed")
    return jobs,cfg


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--write",action="store_true")
    j,c=plan(p.parse_args().write)
    print(C,len(j),j[MAIN],digest(LOCK))
    for k in ("ngm6","jh","band","lean"):
        print(k,j[MAIN].work(C.n,C.horizon)/j[k].work(C.n,C.horizon))
