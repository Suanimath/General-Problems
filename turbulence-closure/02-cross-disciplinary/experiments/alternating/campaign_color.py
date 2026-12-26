"""Run the pre-existing reserve protocol, changing only the integrators under study."""
from argparse import ArgumentParser
from pathlib import Path
import os
from design import HERE,TRANSPORT
from dispatch import C,digest,common,implementation,bind
from screen import files
from roster_color import plan,LOCK,TUNING


def prediction_sources():
    import march
    stamp=march.sources(common.KEYS["whole"])
    pinned=files()+[LOCK,HERE/"SPACE.md",HERE/"REGISTER.md",HERE/"campaign_color.py",
                    HERE/"roster_color.py"]
    pinned.extend(TUNING/x for x in ("plan.json","batches.csv","windows.csv","selection.csv",
                                      "compile.json","choice.json"))
    stamp.update({os.path.relpath(p,TRANSPORT):digest(p) for p in pinned})
    return stamp


def predict(out,folder,cache,resume):
    import march
    from cohort import launch_fields
    jobs,cfg=plan()
    stamp=prediction_sources()
    make,compile_plan=implementation()
    with bind(march,launch_fields=launch_fields,participants=lambda c:(jobs,cfg),
              sources=lambda c:stamp,compile_plan=compile_plan,Executor=make):
        march.run(folder,out/C.name,cache/C.name,C,resume)


def score(**kw):
    import study
    with bind(study,authorized=plan):
        study.score(**kw)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    modes=parser.add_subparsers(dest="mode",required=True)
    for key in ("predict","score","tables"):
        p=modes.add_parser(key)
        p.add_argument("--out",type=Path,required=True)
        if key=="score":
            for f in ("work","spool"):
                p.add_argument("--"+f,type=Path,required=True)
        if key!="tables":
            for f in ("folder","cache"):
                p.add_argument("--"+f,type=Path,required=True)
        if key=="predict":
            p.add_argument("--resume",action="store_true")
    args=vars(parser.parse_args())
    (predict if args.pop("mode")=="predict" else score)(**args)
