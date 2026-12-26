"""Static integration roster. Does not import the numerical accelerator stack."""
from argparse import ArgumentParser
import json
from rules import (HERE,RESERVE,STABLE,FULL,CASES,Interpolation,budget,
                   describe,replace,array_id,digest,read)
from cohort import (authorized as choose_reserve,launch_fields as starts,
                    LOCK as PREVIOUS)
from competition import initial,raw_source
import tune


def family():
    folder=HERE/"tuning"
    winners=json.loads((folder/"choice.json").read_text())["winners"]
    rows=read(folder/"selection.csv")
    values=[dict(tag=r["tag"],complete=r["complete"]=="True",triggers=int(r["triggers"]),
              criterion=float(r["criterion"]) if r["criterion"] else None) for r in rows]
    jobs=tune.designs()
    if list(jobs)!=[r["tag"] for r in rows] or winners!=tune.choose(values):
        raise ValueError("non-reproducible choice")
    from proposals import alias
    return {k:alias(jobs[winners[k] or r],k)
          for k,r in (("small","small145_200"),("micro","micro145_100"))}


def roster(c,control,chosen):
    p=chosen["micro"]
    guard=replace(p,tag="micro_free",main=replace(p.main,guard=False),
                  early=replace(p.early,guard=False))
    plans={"li":Interpolation(),**chosen,"micro_free":guard}
    for tag in ("lean","jh","ngm6","band","strip","two_head","tuned_clock_jh","tuned_guard_jh"):
        plans[tag]=control[tag]
    if (any(v.tag!=k for k,v in plans.items()) or p.k!=56 or plans["small"].k!=64
            or not budget(c,p)<budget(c,plans["li"])):
        raise ArithmeticError("invalid plan")
    return plans,describe(c,plans,"micro")


def group_file(c):
    return HERE/"locked"/(c.name+".json")


def required(c,write=False):
    prior,_=choose_reserve()
    jobs,cfg=roster(c,prior,family())
    path=group_file(c)
    data=json.dumps(cfg,indent=2,allow_nan=False)+"\n"
    if write and not path.exists():
        path.parent.mkdir(exist_ok=True,parents=True)
        with path.open("x") as header:
            header.write(data)
    if path.read_text()!=data:
        raise ValueError("method selection changed")
    return jobs,cfg


def load_input(folder,c):
    if c.split=="train":
        if replace(c,bits=32,name="reserve")!=FULL:
            raise ValueError("incompatible archive")
        from cohort import C
        return starts(folder,C)
    if c.split!="test" or replace(c,bits=32,name="stationary")!=STABLE:
        raise ValueError("unknown official window")
    src,sha=raw_source(folder,c)
    w,ids=initial(src,c)
    old=HERE.parent/"climate"/"results"/"steady64"
    rows=[dict(trajectory=int(r["trajectory"]),raw=r["raw"],input=r["input"])
          for r in read(old/"tracks.csv") if r["tag"]=="ngm6"]
    if ids!=rows or json.loads((old/"run.json").read_text())["source"]!=sha:
        raise ValueError("not the original stationary test inputs")
    return w,ids,sha


def pins(c):
    local=[HERE/name for name in ("competition_set.py","rules.py","tune.py","bridge.py",
          "backend.py","run.py","records.py","grade.py","REGISTER.md","TUNE.md",
          "tuning/plan.json","tuning/batches.csv","tuning/windows.csv","tuning/selection.csv",
          "tuning/choice.json",
          "validation/gpu32.json",f"validation/gpu{c.bits}.json","validation/spectral.csv")]
    local.extend([group_file(c),PREVIOUS,RESERVE/"tuning"/"choice.json",
                  HERE.parent/"climate"/"results"/"steady64"/"tracks.csv",
                  HERE.parent/"climate"/"results"/"steady64"/"run.json"])
    local.extend(RESERVE/f for f in ("panel.py","cohort.py","proposals.py"))
    local.extend(HERE.parent/"learned"/f for f in ("li.py","checkpoint.py","tensors.json",
                                                 "prepare.py","requirements.txt"))
    import os
    return {os.path.relpath(k,HERE):digest(k) for k in local}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true")
    p.add_argument("--cases",nargs="+",choices=CASES,required=True)
    args=p.parse_args()
    for name in args.cases:
        c=CASES[name]
        jobs,cfg=required(c,args.write)
        print(name,len(jobs),budget(c,jobs["micro"])/budget(c,jobs["li"]),digest(group_file(c)))
