"""Cost and trajectory experiment for the predeclared radial and JH-Smag transfers."""
from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
import os
import json
import sys
from storage import HERE,BASE,ROOT,FIT,RUN,PARENT,choose,physical,common,bind,digest
from config import SEED
from verify_device import gate
import run_tail

LOCK=HERE/"locked"/"next50.json"
PRIMARY="radial"


def plan(write=False):
    jobs=choose()
    cfg=dict(group=asdict(RUN),primary=PRIMARY,seed=SEED,parent=digest(PARENT),
         jobs=[asdict(j) for j in jobs.values()],comparators=[s for s in jobs if s!=PRIMARY],
         split=digest(HERE/"SPLIT.md"),method=digest(HERE/"RADIAL.md"),
         registration=digest(HERE/"REGISTER.md"),
         detail=["radial","ladder","mass","merged","remainder","radial_quick","flux","jhs22",
                 "jhs215","eki","twin_jh","twin_jh163","low_line","low_ngm6","ngm6","band"])
    data=json.dumps(cfg,indent=2,allow_nan=False)+"\n"
    if write:
        LOCK.parent.mkdir(exist_ok=True)
        if not LOCK.exists():
            with LOCK.open("x") as f:
                f.write(data)
    if LOCK.read_text()!=data:
        raise ValueError("different locked coefficients")
    return jobs,cfg


def predict(out,folder,cache,resume):
    from variant import implementation
    import march
    jobs,cfg=plan()
    gate(jobs)
    stamp=run_tail.sources()
    paths=[HERE/p for p in ("SPLIT.md","REGISTER.md","RADIAL.md","storage.py","variant.py",
               "reference_flow.py","verify_device.py","study_response.py","validation/proof.json",
               "validation/checks.csv","strain/README.md","strain/strain.py","strain/clock.py")]
    paths.extend((LOCK,PARENT))
    stamp.update({os.path.relpath(p,ROOT/"transport"):digest(p) for p in paths})
    factory,compile_fn=implementation()
    with physical(),bind(march,launch_fields=run_tail.launch,participants=lambda c:(jobs,cfg),
             sources=lambda c:stamp,compile_plan=compile_fn,Executor=factory):
        march.run(folder,out/RUN.name,cache/RUN.name,RUN,resume)


def score(**kw):
    import study,tally
    sys.path.insert(0,str(ROOT/"halo"))
    import run_memory
    with bind(study,authorized=plan,archive=run_tail.archive,C=RUN,LOCK=PARENT,certify=lambda row:row),\
          bind(run_memory,calibration=run_tail.calibration),bind(tally,amortize=run_memory.amortize):
        study.score(**kw)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="mode",required=True)
    sub.add_parser("lock")
    for name in ("predict","score","tables"):
        p=sub.add_parser(name)
        p.add_argument("--out",type=Path,required=True)
        if name!="tables":
            for k in ("folder","cache"):
                p.add_argument("--"+k,type=Path,required=True)
        if name=="score":
            for k in ("work","spool"):
                p.add_argument("--"+k,type=Path,required=True)
        if name=="predict":
            p.add_argument("--resume",action="store_true")
    args=vars(parser.parse_args())
    cmd=args.pop("mode")
    if cmd=="lock":
        jobs,_=plan(True)
        print(digest(LOCK),len(jobs),jobs[PRIMARY])
    else:
        (predict if cmd=="predict" else score)(**args)
