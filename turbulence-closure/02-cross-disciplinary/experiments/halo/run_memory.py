"""Run the reserve study with the same protected output, timing and score contracts."""
from argparse import ArgumentParser
from pathlib import Path
import os
from lattice import HERE,TRANSPORT,Memory,FIT
from memory_dispatch import C,common,digest,bind,implementation
from calibrate_memory import files,TUNING
from roster_memory import plan,PRIMARY,LOCK


def predict(out,folder,cache,resume):
    import march
    from cohort import launch_fields
    jobs,cfg=plan()
    stamp=march.sources(common.KEYS["whole"])
    paths=files()+[LOCK,HERE/"REGISTER.md",HERE/"roster_memory.py",HERE/"run_memory.py"]
    paths.extend(TUNING/p for p in ("plan.json","batches.csv","windows.csv",
                                     "compile.json","selection.csv","choice.json"))
    stamp.update({os.path.relpath(p,TRANSPORT):digest(p) for p in paths})
    make,compile_plan=implementation()
    with bind(march,launch_fields=launch_fields,participants=lambda c:(jobs,cfg),
                    sources=lambda c:stamp,compile_plan=compile_plan,Executor=make):
        march.run(folder,out/C.name,cache/C.name,C,resume)


def calibration(j,src,n):
    """Pessimistically pay for the full calibration used by a given closure."""
    if j.main is None or j.main.method in ("visible","ngm6","ngm4","edge"):
        return 0.,0.
    path=(FIT/"calibration.csv" if isinstance(j.main,Memory) and
          j.main.method in ("joint","flux") else TRANSPORT/"fit"/"calibration_cost.csv")
    [c]=[r for r in common.read(path) if r["src"]==src and int(r["n"])==n]
    return float(c["total_s"]),float(c["units"])


def amortize(c,out,jobs,cfg,resources):
    from tally import affordable
    rows=[]
    for m in cfg["detail"]:
        offline,units=calibration(jobs[m],c.src,c.n)
        val=resources[m]
        fixed=val["setup_s"]+offline
        for b,base in resources.items():
            if m==b:
                continue
            wall=val["wall_s"]
            work=val["fft_units"]
            begin,end=affordable(fixed-base["setup_s"],base["wall_s"]-wall)
            f,l=affordable(units,base["fft_units"]-work)
            rows.append(dict(tag=m,base=b,offline_s=offline,solver_s=wall,job_s=val["job_s"],
                       with_fit_s=fixed+wall,base_job_s=base["job_s"],
                       cold_ratio=(fixed+wall)/base["job_s"],with_fit_fft=work+units,
                       base_fft=base["fft_units"],first_wall=begin,last_wall=end,
                       batches_wall=begin if end is None else None,first_fft=f,last_fft=l,
                       batches_fft=f if l is None else None))
    common.save(out/"amortized.csv",rows)


def compare(r):
    if r["tag"]!=PRIMARY or r["base"]!="vector":
        raise ValueError("wrong registered comparison")
    valid=int(r["common"])==C.count
    cheaper=all(float(r[k+"_ratio"])<1. for k in ("wall_s","device_s","fft_units"))
    lower=float(r["low95"]) if valid else None
    passed=valid and cheaper
    return dict(tag=PRIMARY,base="vector",all_scored=valid,strictly_lower_cost=cheaper,
                low95=lower,high95=float(r["high95"]) if valid else None,
                within_tolerance=passed and lower>-.01,improved=passed and lower>0.)


def score(out,**kw):
    import study,tally
    with bind(study,authorized=plan),bind(tally,amortize=amortize):
        study.score(out,**kw)
    path=out/C.name
    [r]=[d for d in common.read(path/"decision.csv") if d["base"]=="vector"]
    result=compare(r)
    common.save(path/"memory.csv",[result])
    print(result)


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
