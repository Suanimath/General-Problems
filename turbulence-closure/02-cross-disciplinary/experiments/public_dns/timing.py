"""Single-thread, randomized, paired runtime comparison for FIVE fields."""
import argparse
import csv
import gc
import json
import os
from pathlib import Path
import platform
from time import perf_counter_ns,thread_time_ns
import numpy as np
import scipy
from compiled import Compiled
from fields import SIZES,case_samples,ft,grid,resize,ngm,resolved
from model import patch,candidate,compact

MODES={
    "point": ("NGM4","NGM6","NGM8","NGM10","NGM12","LL",
              "compact","tight","compact10","patch","patch9","patch10","band"),
    "project": ("NGM4","NGM6","LL","band"),
}
PADS={"tight":35/32,"compact":9/8,"compact10":5/4,
      "patch":35/32,"patch9":9/8,"patch10":5/4}


def make(lib,n,name,project=False,measure=False):
    opts={"project":project,"measure":measure}
    if name.startswith("NGM"):
        return Compiled(lib,n,int(name[3:])//2,**opts)
    if name=="LL":
        return Compiled(lib,n,0,**opts)
    if name=="band":
        return Compiled(lib,n,-2,gain=1.5,covariance=1.75,**opts)
    if name.startswith("patch"):
        return Compiled(lib,n,-4,gain=1.25,covariance=.125,pad=PADS[name],**opts)
    return Compiled(lib,n,-3,pad=PADS[name],covariance=.125,**opts)


def python_reference(wh,name,project=False):
    if name.startswith("NGM"):
        return ngm(wh,int(name[3:])//2,project=project)
    if name=="LL":
        return resolved(wh,project=project)
    if name=="band":
        return candidate(wh,project=project)
    func=patch if name.startswith("patch") else compact
    return func(wh,pad=PADS[name],project=project)


def time_grid(lib,n,frames,mode,rounds,output,measure=False,seed=26914):
    rng=np.random.default_rng(seed+n)
    plans={}
    init={}
    project=mode=="project"
    for key in MODES[mode]:
        t0=perf_counter_ns()
        plan=make(lib,n,key,project,measure)
        ms=(perf_counter_ns()-t0)*1.e-6
        w=frames[0][-1]
        expected=python_reference(w,key,project)
        obtained=plan(w)
        emax=float(np.max(abs(expected-obtained)))
        rel=float(np.linalg.norm(expected-obtained)/np.linalg.norm(expected))
        if rel>2.e-10:
            raise ArithmeticError((key,emax,rel))
        plans[key]=plan
        init[key]=dict(setup_ms=ms,max_abs_diff=emax,relative_L2=rel)
    for key,plan in plans.items():
        for _ in range(3):
            plan(frames[1][-1])
    order=list(plans)
    batch=8 if n==128 else 1
    out=output/f"{mode}-{n}.csv"
    with out.open("x",newline="") as fp:
        wr=csv.writer(fp,lineterminator="\n")
        wr.writerow(("grid","mode","round","case","index","model","slot",
                     "batch","cpu_ms","wall_ms"))
        gc.disable()
        try:
            for seq in range(rounds):
                case,index,w=frames[seq%len(frames)]
                rng.shuffle(order)
                for slot,key in enumerate(order):
                    plan=plans[key]
                    wt=perf_counter_ns()
                    t=thread_time_ns()
                    for _ in range(batch):
                        plan(w)
                    cpu=(thread_time_ns()-t)*1.e-6/batch
                    wall=(perf_counter_ns()-wt)*1.e-6/batch
                    wr.writerow((n,mode,seq,case,index,key,slot,batch,cpu,wall))
                fp.flush()
                if seq%8==7:
                    print(n,mode,seq+1,flush=True)
        finally:
            gc.enable()
    for plan in plans.values():
        plan.close()
    return init


def main():
    p=argparse.ArgumentParser()
    p.add_argument("lib",type=Path)
    p.add_argument("dns",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--split",default="test",choices=("train","test"))
    p.add_argument("--rounds",type=int,default=32)
    p.add_argument("--cpu",type=int)
    p.add_argument("--measure",action="store_true")
    args=p.parse_args()
    if args.cpu is not None:
        os.sched_setaffinity(0,{args.cpu})
    output=args.output
    output.mkdir(parents=True,exist_ok=True)
    meta={"platform":platform.platform(),"python":platform.python_version(),
          "numpy":np.__version__,"scipy":scipy.__version__,"measure":args.measure,
          "cpu":args.cpu,"split":args.split,"rounds":args.rounds}
    for n,cases in [(128,[1,2]),(512,[3,4])]:
        frames=[]
        for c in (cases if args.split=="test" else cases[:1]):
            ids=[0,5,10,15] if args.split=="test" else [0,1,8,20]
            for j,w in case_samples(args.dns,c,args.split,ids):
                wh=resize(ft(w),SIZES[c])*grid(n)[-1]
                frames.append((c,j,np.ascontiguousarray(wh)))
        for mode in MODES:
            meta[f"{mode}-{n}"]=time_grid(args.lib.resolve(),n,frames,mode,args.rounds,
                                          output,args.measure)
            (output/"setup.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    main()
