"""The complete next50 list, constructed before opening these 50 trajectories."""
from argparse import ArgumentParser
from dataclasses import replace,asdict
import json
import math
from config import (HERE,RUN,previous,SEED,TUNE,digest,proposed,Model,Cascade,
                    GROUPS,T,BUDGET)
from select_rates import choice
from cohort import authorized

NAME="ladder"
LOCK=HERE/"locked"/"next50.json"
BASES=("ngm6","jh","ngm4","fast","vector","ngm6_guard","jh_guard","ngm6_safe","jh_safe",
       "tuned_guard_jh","tuned_clock_jh","clock_ngm6","strip","drift","lean","band")
EXTRA=("two","ngmr","band_safe")
GROUP_TAGS=("ladder","low_jh","low_ngm6","low_line")


def equiv(coeff):
    """Translate a grid-based JH coefficient into the existing A parametrization."""
    K=32.
    orig=(1.-.95/math.log(K))**(-1./6.)/math.pi
    return 2.*(orig/coeff)**4


def configure(chosen):
    legacy,_=previous.plan()
    older,_=authorized()
    jobs={k:legacy[k] for k in BASES}
    for k in EXTRA:
        jobs[k]=previous.Route(**vars(older[k]),compressed=False,channels=0)
    for key,k in zip(GROUPS,GROUP_TAGS,strict=True):
        jobs[k]=replace(chosen[key],tag=k)
    p=jobs[NAME].main
    m=jobs[NAME].multiple

    def add(tag,q,m=m):
        if tag in jobs:
            raise ValueError("duplicate")
        jobs[tag]=proposed(tag,q,m)

    def twin(method,**kw):
        return Model(method,p.k,p.cap,scheme="wide4",**kw)

    add("ladder_free",replace(p,guard=False))
    add("outward",replace(p,profile="outward"))
    add("visible",twin("visible"))
    add("flux",twin("flux"))
    add("clock_edge",twin("edge"))
    add("twin_ngm6",twin("ngm6"))
    add("twin_jh",twin("jh"))
    add("twin_jh163",twin("jh",A=1.63))
    add("eki",twin("jh",A=equiv(.32)))
    add("square",twin("jh",A=equiv(.2958145144)))
    add("line",twin("line",rate=1.5,every=4,folded=True))
    for k in ("low_jh","low_ngm6","low_line","twin_ngm6","twin_jh163"):
        add(k+"_free",replace(jobs[k].main,guard=False),jobs[k].multiple)
    for k in ("ladder","flux","jh","edge"):
        q=(Cascade("flux",160,.145,scheme="wide4") if k=="ladder"
           else Model(k,160,.145,scheme="wide4",A=1.63 if k=="jh" else 2.))
        add(k+"160",q,2)
    add("micro",Model("line",56,.165,rate=1.5,scheme="wide4",every=4,folded=True),2)
    add("ngm6_border",Model("ngm6",32,.145,scheme="wide4"),7)
    if len(jobs)!=45 or any(k!=j.tag for k,j in jobs.items()):
        raise ArithmeticError("roster change")
    return jobs


def plan(write=False):
    selected,rec=choice()
    jobs=configure(selected)
    cfg=dict(group=asdict(RUN),seed=SEED,primary=NAME,jobs=[asdict(j) for j in jobs.values()],
             comparators=[k for k in jobs if k!=NAME],registry=digest(previous.LOCK),
             input_plan=digest(previous.INPUT_PLAN),choice=digest(TUNE/"choice.json"),
             split=digest(HERE/"HOLDOUT.md"),settings=rec["selected"],budget=float(BUDGET),
             detail=[NAME,"ladder_free","ladder160","outward","flux","flux160","vector","strip",
                    "low_jh","low_ngm6","low_line","twin_ngm6","twin_jh","twin_jh163","eki",
                    "square","jh","ngm6","band","tuned_clock_jh","micro"])
    raw=json.dumps(cfg,indent=2,allow_nan=False)+"\n"
    if write and not LOCK.exists():
        LOCK.parent.mkdir(exist_ok=True)
        with LOCK.open("x") as f:
            f.write(raw)
    if LOCK.read_text()!=raw:
        raise ValueError("change after registration")
    return jobs,cfg


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--write",action="store_true")
    jobs,cfg=plan(parser.parse_args().write)
    print(digest(LOCK),len(jobs),jobs[NAME])
    for k in ("ngm6","jh","band","vector","low_jh","low_ngm6","low_line","flux"):
        print(k,jobs[NAME].work(64,T)/jobs[k].work(64,T))
    print("LI",jobs[NAME].work(64,T)/BUDGET)
