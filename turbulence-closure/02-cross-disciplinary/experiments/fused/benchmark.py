"""Timing-only calibration, followed by blind-integration calls on fixed states.

The DNS reference and archival scores are deliberately not loaded here.
Run score_archive.py to evaluate completed predictions after timing.
"""
import argparse
import json
import os
from pathlib import Path
import platform
from time import perf_counter_ns,thread_time_ns

from engine import Engine,Grid,MODES,COST,LES,HERE
import numpy as np
from holdout import input_frame,array_hash,sha,EXPECTED,publish
from run import save_rows
from solver import initial

SEED=20261226
TRAIN="36bf3ba9c87ac50cca1f636beaa4b19a23a4db6581c52004f904c87e217e6383"
METHODS=tuple(MODES)


def timed(e,w,k,dt):
    start=perf_counter_ns()
    cpu=thread_time_ns()
    failure=e.call(w,k,dt)
    elapsed=thread_time_ns()-cpu
    wall=perf_counter_ns()-start
    return dict(cpu_ms=elapsed*1.e-6,wall_ms=wall*1.e-6,failed_step=failure)


def calibrate(plans,dns,dest):
    if sha(dns/"Case1-train.mat")!=TRAIN:
        raise ValueError("training data changed")
    w=Grid(LES).project(initial(dns))
    rng=np.random.default_rng(SEED)
    for plan in plans.values():
        if plan.call(w,50,.0005):
            raise ArithmeticError("warmup failed")
    rounds=[]
    doses={name:[] for name in METHODS}
    for i in range(12):
        for slot,method in enumerate(rng.permutation(METHODS)):
            t=timed(plans[method],w,100,.0005)
            if t["failed_step"]:
                raise ArithmeticError("calibration failed")
            doses[method].append(t["cpu_ms"])
            rounds.append(dict(block=i,slot=slot,method=method,**t))
    save_rows(dest/"calibration.csv",rounds)
    costs=np.array(doses["ngm6"])
    table={}
    for name in METHODS:
        r=float(np.median(doses[name]/costs))
        cpu=min(2000,max(100,5*int(90/r))) if name!="ngm6" else 500
        table[name]=dict(ratio=r,per_step=COST[name],main=500,
                         work=5*int(2500/COST[name]),cpu=cpu,matched_dt=2000)
        print(name,table[name],flush=True)
    return table


def configuration(lib,core):
    return dict(seed=SEED,core=core,training_sha256=TRAIN,test_sha256=EXPECTED,python=platform.python_version(),
                numpy=np.__version__,platform=platform.platform(),binary=sha(lib),
                code={f:sha(HERE/f) for f in ["advance.cpp","engine.py","PLAN.md","benchmark.py"]})


def schedule(frame,table):
    tasks=[]
    for m in METHODS:
        counts={}
        regimes=["main","work","cpu"]
        if frame in (0,9,19):
            regimes.append("matched_dt")
        for name in regimes:
            counts.setdefault(table[m][name],[]).append(name)
        for count,tags in counts.items():
            tasks.append((m,count,"+".join(tags)))
    rng=np.random.default_rng(SEED+frame)
    rng.shuffle(tasks)
    return tasks


def trajectory(j,plans,folder,table,dest,cache):
    raw,info=input_frame(folder/"Case1-test.mat",j)
    w0=Grid(LES).project(raw)
    del raw
    runs=schedule(j,table)
    entries=[]
    storage={}
    for slot,(method,k,tags) in enumerate(runs):
        solver=plans[method]
        dt=.25/k
        report=timed(solver,w0,k,dt)
        tag=f"{method}_{k}"
        digest=""
        if not report["failed_step"]:
            fields=solver.fields.copy()
            if not (np.isfinite(fields).all() and np.array_equal(fields[0],w0)):
                raise ArithmeticError("nonfinite or incorrect initial state")
            digest=array_hash(fields)
            storage[tag]=fields
        entries.append(dict(frame=j,method=method,key=tag,slot=slot,steps=k,dt=dt,labels=tags,
                            fft_units=k*COST[method],**report,raw_sha256=info["raw_sha256"],
                            start=array_hash(w0),fields=digest))
    np.savez(cache/f"frame{j:02d}.npz",**storage)
    save_rows(dest/f"time{j:02d}.csv",entries)
    print(f"{j:02d} {len(entries)} integrations; "
          f"{sum(t['cpu_ms'] for t in entries)/1000:.2f}s cpu",flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("lib",type=Path)
    p.add_argument("dns",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("cache",type=Path)
    p.add_argument("--cpu",type=int,required=True)
    args=p.parse_args()
    os.sched_setaffinity(0,{args.cpu})
    dest=args.out
    for d in (dest,args.cache):
        d.mkdir(exist_ok=True,parents=True)
    if sha(args.dns/"Case1-test.mat")!=EXPECTED:
        raise ValueError("incorrect Case 1 file")
    config=configuration(args.lib,args.cpu)
    plans={}
    setup={}
    for method in METHODS:
        t=perf_counter_ns()
        plans[method]=Engine(args.lib,method)
        setup[method]=(perf_counter_ns()-t)*1.e-6
    meta=dest/"settings.json"
    if meta.exists():
        saved=json.loads(meta.read_text())
        if saved["config"]!=config:
            raise ValueError("changed code, binary, core or file")
        table=saved["schedule"]
        for plan in plans.values():
            plan.call(Grid(LES).project(initial(args.dns)),50,.0005)
    else:
        table=calibrate(plans,args.dns,dest)
        publish(meta,dict(config=config,schedule=table,plan_wall_ms=setup))
    for j in range(20):
        if (dest/f"time{j:02d}.csv").exists():
            if not (args.cache/f"frame{j:02d}.npz").exists():
                raise ValueError("previous timings exist but cache is absent")
            continue
        trajectory(j,plans,args.dns,table,dest,args.cache)
    for plan in plans.values():
        plan.close()


if __name__=="__main__":
    main()
