"""Costed, synchronized replay of the selected low-cost models and native JAX-CFD LI."""
from argparse import ArgumentParser
from contextlib import contextmanager
from dataclasses import dataclass,asdict
from pathlib import Path
import json
import os
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
MATCH=BASE/"match"
LOCK=HERE/"locked"/"next50.json"
VERIFY=HERE/"validation"
sys.path.insert(0,str(MATCH))
import rules
from rules import (common,Interpolation,step_count,digest,array_id,weights,
                   OPERATIONS,budget,SEED)
import competition_set
import records
import grade
sys.path.insert(0,str(BASE/"cascade"))
import run_tail
import roster_tail
from config import bind,physical,engines,RUN,COUNT,options,choose,BUDGET
import blind

TAGS=("ladder","low_line","micro","low_jh","low_ngm6","ladder_free",
      "twin_jh163","twin_ngm6","flux","vector","band")


@dataclass(frozen=True)
class Joint(common.Group):
    bits:int=32

    def blocks(self):
        return rules.Contest.blocks(self)

    def __post_init__(self):
        if self.bits!=32 or common.Group(**{k:v for k,v in vars(self).items()
                                             if k!="bits"})!=RUN:
            raise ValueError("wrong 50-member conference")


C=Joint(**asdict(RUN))


def checked(c):
    if c!=C:
        raise ValueError("wrong window or precision")


def inputs(folder,c):
    checked(c)
    return run_tail.launch(folder,RUN)


def collection(selected):
    jobs={"li":Interpolation(),**{k:selected[k] for k in TAGS}}
    if (len(jobs)!=12 or any(k!=j.tag for k,j in jobs.items())
          or not np.isclose(budget(C,jobs["li"]),C.count*BUDGET,atol=0.,rtol=1.e-15)):
        raise ArithmeticError("mismatched group")
    cfg=rules.describe(C,jobs,"ladder")
    cfg.update(comparators=[k for k in jobs if k!="ladder"],detail=list(jobs))
    return jobs,cfg


def required(c,write=False):
    checked(c)
    selected,previous=roster_tail.plan()
    jobs,cfg=collection(selected)
    cfg.update(parent=digest(roster_tail.LOCK),registration=digest(HERE/"REGISTER.md"),
               selection=previous["choice"],first_seed=SEED+4000)
    data=json.dumps(cfg,indent=2,allow_nan=False)+"\n"
    if write and not LOCK.exists():
        LOCK.parent.mkdir(exist_ok=True,parents=True)
        with LOCK.open("x") as f:
            f.write(data)
    if LOCK.read_text()!=data:
        raise ValueError("altered LI panel")
    return jobs,cfg


def approved():
    info=json.loads((VERIFY/"checks.json").read_text())
    if (info["parent"]!=digest(LOCK) or info["model"]!=weights.SHA or
            info["batch"]!=50 or not info["restart"] or
            max(info["relative"])>=5.e-5 or info["precision"]!="highest" or
            info["bits"]!=32 or info["graph_mac"]!=OPERATIONS or
            info["input"]!=digest(MATCH/"validation"/"cpu32.json") or
            digest(VERIFY/"spectral.csv")!=info["solver"]):
        raise ArithmeticError("non-reproducible checks")
    v=common.read(VERIFY/"spectral.csv")
    if ({r["tag"] for r in v}!=set(TAGS) or len(v)!=info["cases"] or
            not all(0.<=float(r["relative"])<1.e-10 for r in v)):
        raise ArithmeticError("unverified comparison")


def pins(c):
    checked(c)
    approved()
    paths=[HERE/k for k in ("paired50.py","preflight.py","REGISTER.md",
                            "validation/checks.json","validation/spectral.csv")]
    paths.extend([LOCK,roster_tail.LOCK])
    paths.extend(MATCH/k for k in ("competition_set.py","rules.py","tune.py","bridge.py",
          "backend.py","run.py","records.py","grade.py","validate.py","REGISTER.md",
          "validation/cpu32.json","validation/gpu32.json"))
    paths.extend(BASE/"learned"/k for k in ("li.py","checkpoint.py","tensors.json",
                                            "prepare.py","requirements.txt"))
    paths.extend(run_tail.files())
    paths.extend(BASE/"cascade"/k for k in ("run_tail.py","roster_tail.py","REGISTER.md",
                      "blind/__init__.py","blind/__main__.py","blind/adapter.py",
                      "blind/metadata.json","tuning/choice.json","tuning/compile.json",
                      "tuning/plan.json","tuning/batches.csv","tuning/selection.csv",
                      "tuning/windows.csv"))
    paths.append(BASE/"halo"/"run_memory.py")
    # run.stamp adds the lower-level march solver ledger on the GPU. All of its
    # entries are still checked in records.locked without importing CUDA here.
    return {os.path.relpath(p,MATCH):digest(p) for p in paths}


@contextmanager
def conditions():
    if len(rules.CONFIGS)!=4 or (C.blocks()[0],C.blocks()[-1])!=((0,6),(496,3)):
        raise ArithmeticError("incorrect ordering")
    with bind(rules,CONFIGS=rules.CONFIGS+(C,)),bind(records,pins=pins):
        yield


def forecast(work,folder,out,cache,resume):
    # Set the SONAME before loading the spectral executor (including the new kernels).
    sys.path.insert(0,str(MATCH))
    import backend
    sys.path.insert(0,str(MATCH))
    import run
    if (run.__file__ is None or Path(run.__file__).resolve()!=MATCH/"run.py"
          or backend.propagate.fft_api is not backend.cuda13_fft):
        raise ValueError("wrong solver or FFT ABI")
    factory,compile_plan=engines()
    with conditions(),physical(),bind(run,required=required,load_input=inputs,pins=pins,
                                         Executor=factory,compile_plan=compile_plan):
        run.solve(C,work,folder,out/C.name,cache/C.name,resume)


def score(work,spool,folder,out,cache):
    sys.path.insert(0,str(BASE/"halo"))
    import run_memory
    with conditions(),bind(grade,required=required,CASES={C.name:C},load_input=inputs,
            iter_trajectories=blind.iter_trajectories,verified_info=blind.verified_info,
            amortize=run_memory.amortize),bind(run_memory,calibration=run_tail.calibration):
        grade.main([C.name],out,work,spool,folder,cache)


if __name__=="__main__":
    opt=ArgumentParser(description=__doc__)
    q=opt.add_subparsers(dest="mode",required=True)
    q.add_parser("lock")
    for name in ("predict","score","tables"):
        p=q.add_parser(name)
        p.add_argument("--out",type=Path,required=True)
        if name!="tables":
            for k in ("work","folder","cache"):
                p.add_argument("--"+k,type=Path,required=True)
        if name=="predict":
            p.add_argument("--resume",action="store_true")
        if name=="score":
            p.add_argument("--spool",type=Path,required=True)
    args=vars(opt.parse_args())
    cmd=args.pop("mode")
    if cmd=="lock":
        jobs,_=required(C,True)
        print(digest(LOCK),[budget(C,j)/budget(C,jobs["li"]) for j in jobs.values()])
    elif cmd=="tables":
        score(work=None,spool=None,folder=None,cache=None,**args)
    elif cmd=="predict":
        forecast(**args)
    else:
        score(**args)
