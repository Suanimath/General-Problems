"""Controls are resolved from their original locked definitions. No future-field import."""
from argparse import ArgumentParser
from dataclasses import asdict,replace
import json
from lattice import HERE,Memory
from memory_dispatch import C,SEED,INPUT_PLAN,previous,make,digest
from calibrate_memory import selected,TUNING

LOCK=HERE/"locked"/"reserve.json"
PRIMARY="halo"
PRESERVE=("ngm6","jh","ngm4","fast","vector","vector_free","ngm6_guard","jh_guard",
          "ngm6_safe","jh_safe","tuned_guard_jh","tuned_clock_jh","jh_tuned_twin_clock",
          "clock_ngm6","strip","drift","lean","band")


def configure(p):
    if not isinstance(p,Memory) or p.subset!="odd" or p.method!="joint":
        raise ValueError("incorrect winner")
    old,_=previous.plan()
    jobs={tag:old[tag] for tag in PRESERVE}
    def new(tag,**kw):
        if tag in jobs:
            raise ValueError("duplicate method")
        jobs[tag]=make(tag,replace(p,**kw))
    new(PRIMARY)
    new("halo_free",guard=False)
    new("halo_unit",rate=1.)
    new("halo_angle",angular=True)
    new("upper",subset="upper")
    new("bare",subset="bare")
    for subset in ("odd","bare"):
        new(subset+"_flux",method="flux",rate=1.,subset=subset)
        new(subset+"_scaled",method="visible",rate=1.,subset=subset)
        new(subset+"_galerkin",method="visible",rate=1.,subset=subset,cap=0.,guard=False)
        new(subset+"_jh",method="jh",rate=1.,subset=subset)
        new(subset+"_jh163",method="jh",rate=1.,subset=subset,A=1.63)
    # Compare the previously examined spectral flux setting at its own frequency.
    jobs["flux160"]=make("flux160",Memory("flux",160,.145,subset="bare"))
    # Allow NGM6 to use the candidate's own time step, prefix, clock and tensor contraction.
    source=old["clock_ngm6"]
    step=replace(source.main,k=p.k,cap=p.cap,scheme=p.scheme,guard=True)
    jobs["twin_ngm6"]=replace(source,tag="twin_ngm6",main=step,
                              early=replace(step,k=p.k*2,cap=.088))
    if len(jobs)!=36 or list(jobs)[:2]!=["ngm6","jh"]:
        raise ArithmeticError("incomplete roster")
    return jobs


def plan(write=False):
    chosen,spec=selected()
    jobs=configure(chosen.main)
    cfg=dict(group=asdict(C),seed=SEED,primary=PRIMARY,comparators=[k for k in jobs if k!=PRIMARY],
             jobs=[asdict(j) for j in jobs.values()],input_plan=digest(INPUT_PLAN),
             vector_plan=digest(previous.LOCK),choice=digest(TUNING/"choice.json"),
             selected=spec["tag"],passed=spec["passed"],
             detail=[PRIMARY,"vector","bare","odd_flux","bare_flux","flux160","odd_scaled",
                     "odd_jh","bare_jh","bare_jh163","twin_ngm6","lean","strip"])
    raw=json.dumps(cfg,indent=2,allow_nan=False)+"\n"
    if write and not LOCK.exists():
        LOCK.parent.mkdir(exist_ok=True)
        with LOCK.open("x") as f:
            f.write(raw)
    if raw!=LOCK.read_text():
        raise ValueError("selection changed")
    return jobs,cfg


if __name__=="__main__":
    a=ArgumentParser()
    a.add_argument("--write",action="store_true")
    j,c=plan(a.parse_args().write)
    print(digest(LOCK),len(j),c["passed"],j[PRIMARY])
    for k in ("vector","ngm6","jh","band","lean","twin_ngm6","bare_jh"):
        print(k,j[PRIMARY].work(C.n,C.horizon)/j[k].work(C.n,C.horizon))
