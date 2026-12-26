"""Optimized Cartesian vs harmonic NGM and four same-input cost budgets.

The forecast jobs never see the reference DNS cache. See evaluate.py for scoring.
"""
import argparse
import os
from pathlib import Path
from time import perf_counter_ns
from spin import BASE,HERE,Grid,Harmonic,Engine,initial,save_rows
from benchmark import (timed,configuration,TRAIN,EXPECTED,sha,input_frame,
                       array_hash,publish,COST as original_cost)
from holdout import load
import numpy as np

SEED=261226
COST={"ngm4":15,"ngm6":19,"visible":10,"band":original_cost["band"],
      "cart4":18,"cart6":25}
MAIN=("ngm4","ngm6","visible","band")
BUDGETS=("main","work9500","work12500","cpu")


def plans(lib):
    kernels={}
    setup={}
    for m in COST:
        t=perf_counter_ns()
        if m.startswith("ngm"):
            kernels[m]=Harmonic(lib,m)
        else:
            kernels[m]=Engine(lib,m.replace("cart","ngm"))
        setup[m]=(perf_counter_ns()-t)*1.e-6
    return kernels,setup


def derive(rows):
    def time(m):
        sample=[r for r in rows if r["method"]==m]
        if [int(r["block"]) for r in sample]!=list(range(12)):
            raise ValueError("invalid calibration")
        return np.array([float(r["cpu_ms"]) for r in sample])
    settings={}
    for m in COST:
        r=float(np.median(time(m)/time("ngm6")))
        item=dict(per_step=COST[m],ratio=r,main=500)
        if m in MAIN:
            item.update(work9500=5*int(1900/COST[m]),work12500=5*int(2500/COST[m]),
                        cpu=500 if m=="ngm6" else min(2000,max(100,5*int(90/r))))
        settings[m]=item
    return settings


def prepare(lib,core,dns,out,kernels,setup):
    meta=configuration(lib,core)
    meta.update(seed=SEED,harmonic={f:sha(HERE/f) for f in
                 ["trial.py","PLAN.md","harmonic.cpp","spin.py"]})
    w=Grid(128).project(initial(dns))
    for plan in kernels.values():
        if plan.call(w,50,.0005):
            raise ArithmeticError("warmup failure")
    manifest=out/"schedule.json"
    if manifest.is_file():
        old=load(manifest)
        if old["meta"]!=meta:
            raise ValueError("source, platform or core changed")
        return old["counts"]
    rng=np.random.default_rng(SEED)
    rows=[]
    for j in range(12):
        for seq,m in enumerate(rng.permutation(list(COST))):
            t=timed(kernels[m],w,100,.0005)
            if t["failed_step"]:
                raise ValueError("calibration failure")
            rows.append(dict(block=j,seq=seq,method=m,**t))
    counts=derive(rows)
    save_rows(out/"calibration.csv",rows)
    publish(manifest,dict(meta=meta,counts=counts,setup_wall_ms=setup))
    print(counts,flush=True)
    return counts


def jobs(frame,counts):
    tasks=[]
    for m in COST:
        labels={}
        for case in BUDGETS:
            if case in counts[m]:
                labels.setdefault(counts[m][case],[]).append(case)
        for n,tags in labels.items():
            tasks.append((m,n,"+".join(tags)))
    np.random.default_rng(SEED+frame).shuffle(tasks)
    return tasks


def block(j,counts,kernels,dns,out,cache):
    filename=out/f"time{j:02d}.csv"
    states=cache/f"frame{j:02d}.npz"
    if filename.exists():
        if not states.exists():
            raise ValueError("timing file already exists but state cache is missing")
        return
    v,meta=input_frame(dns/"Case1-test.mat",j)
    w=Grid(128).project(v)
    del v
    rows=[]
    store={}
    for slot,(m,n,tags) in enumerate(jobs(j,counts)):
        e=kernels[m]
        t=timed(e,w,n,.25/n)
        key=f"{m}_{n}"
        digest=""
        if not t["failed_step"]:
            store[key]=e.fields.copy()
            if not np.array_equal(store[key][0],w) or not np.isfinite(store[key]).all():
                raise ArithmeticError("state mismatch")
            digest=array_hash(store[key])
        rows.append(dict(frame=j,slot=slot,method=m,key=key,steps=n,dt=.25/n,labels=tags,
                         fft_units=n*COST[m],**t,raw_sha256=meta["raw_sha256"],
                         start=array_hash(w),fields=digest))
    np.savez(states,**store)
    save_rows(filename,rows)
    print(j,len(rows),round(sum(r["cpu_ms"] for r in rows)/1000,1),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("lib",type=Path)
    p.add_argument("dns",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("cache",type=Path)
    p.add_argument("--cpu",type=int,required=True)
    opts=p.parse_args()
    os.sched_setaffinity(0,{opts.cpu})
    if (sha(opts.dns/"Case1-test.mat")!=EXPECTED or sha(opts.dns/"Case1-train.mat")!=TRAIN):
        raise ValueError("unexpected source")
    for directory in (opts.cache,opts.out):
        directory.mkdir(parents=True,exist_ok=True)
    models,overhead=plans(opts.lib)
    schedule=prepare(opts.lib,opts.cpu,opts.dns,opts.out,models,overhead)
    for frame in range(20):
        block(frame,schedule,models,opts.dns,opts.out,opts.cache)
    for engine in models.values():
        engine.close()
