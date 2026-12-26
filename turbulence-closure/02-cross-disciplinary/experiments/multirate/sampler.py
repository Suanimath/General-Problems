"""CPU implementation of the frozen multirate comparison."""
import argparse
import ctypes as ct
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"harmonic"
sys.path[:0]=[str(BASE),str(HERE.parent/"symmetry")]
from spin import Harmonic,Engine,Grid,initial,validate,save_rows,discrepancy
from engine import ROLLOUT,MODES,COST
from benchmark import (timed,configuration,TRAIN,EXPECTED,sha,input_frame,array_hash,publish)
from holdout import load
import numpy as np

SEED=61326
METHODS={**MODES,"aligned":-2}
EXTRA={"ngm4":10,"ngm6":14,"visible":5,"band":COST["band"]-5,"aligned":COST["band"]-5}
RULES={"every":1,"linear":4,"hold":-4}
TASKS=[(m,r) for r in ("every","linear") for m in METHODS]+[("aligned","hold")]
STEPS=500
DT=.0005


def schedule(j):
    tasks=TASKS.copy()
    np.random.default_rng(SEED+j).shuffle(tasks)
    return tasks


def updates(rule,steps):
    return steps if rule=="every" else sum(j<3 or j%4==0 for j in range(steps))


def cost(m,r,steps=STEPS):
    return steps*5+updates(r,steps)*EXTRA[m]


class Sampler:
    def __init__(self,lib,name,rule,n=128):
        self.name=name
        self.rule=rule
        self.n=n
        self.lib=ct.CDLL(str(Path(lib).resolve()))
        p,i,d=ct.c_void_p,ct.c_int,ct.c_double
        self.lib.make_rate.argtypes=[i,i]
        self.lib.make_rate.restype=p
        self.lib.free_rate.argtypes=[p]
        self.lib.free_rate.restype=None
        self.lib.eval_aligned.argtypes=[p,p,p,p]
        self.lib.eval_aligned.restype=d
        self.lib.run_rate.argtypes=[p,p,p,d,i,i,p]
        self.lib.run_rate.restype=i
        self.ptr=self.lib.make_rate(n,METHODS[name])
        if not self.ptr:
            raise ValueError("plan failure")
        self.fields=np.empty((6,n,n//2+1),np.complex128)
        self.counters=np.zeros(2,np.int32)

    def aligned(self,w):
        validate(w,self.n)
        if not self.ptr or self.name!="aligned":
            raise ValueError("expected aligned plan")
        a,s=np.empty_like(w),np.empty_like(w)
        u=self.lib.eval_aligned(self.ptr,w.ctypes.data,a.ctypes.data,s.ctypes.data)
        return a,s,u

    def call(self,w,steps,dt):
        validate(w,self.n)
        if not self.ptr or steps<=0 or steps%5 or steps>=2**31 or not 0.<dt<1:
            raise ValueError("invalid schedule")
        if np.shares_memory(w,self.fields):
            raise ValueError("input and output must be disjoint")
        return self.lib.run_rate(self.ptr,w.ctypes.data,self.fields.ctypes.data,
                                 dt,int(steps),RULES[self.rule],self.counters.ctypes.data)

    def close(self):
        if getattr(self,"ptr",None):
            self.lib.free_rate(self.ptr)
            self.ptr=None

    def __del__(self):
        self.close()


def block(j,plans,dns,out,cache):
    data=out/f"time{j:02d}.csv"
    path=cache/f"frame{j:02d}.npz"
    if data.exists():
        if not path.is_file():
            raise ValueError("missing prediction with time already recorded")
        return
    state,info=input_frame(dns/"Case1-test.mat",j)
    w=Grid(128).project(state)
    del state
    fields,rows={},[]
    for slot,(m,r) in enumerate(schedule(j)):
        plan=plans[m,r]
        key=f"{m}_{r}"
        obs=timed(plan,w,STEPS,DT)
        digest=""
        if not obs["failed_step"]:
            if plan.counters[0]!=updates(r,STEPS):
                raise ValueError("bad update count")
            fields[key]=plan.fields.copy()
            if not np.array_equal(fields[key][0],w) or not np.isfinite(fields[key]).all():
                raise ValueError("bad output")
            digest=array_hash(fields[key])
        rows.append(dict(frame=j,slot=slot,method=m,rule=r,key=key,steps=STEPS,dt=DT,
                         refresh=plan.counters[0],extra_guards=plan.counters[1],fft_units=cost(m,r),
                         **obs,raw_sha256=info["raw_sha256"],start=array_hash(w),fields=digest))
    np.savez(path,**fields)
    save_rows(data,rows)
    print(j,len(rows),round(sum(x["cpu_ms"] for x in rows)*.001,2),flush=True)


def experiment(lib,dns,out,cache,cpu):
    os.sched_setaffinity(0,{cpu})
    for p in (out,cache):
        p.mkdir(exist_ok=True,parents=True)
    if sha(dns/"Case1-test.mat")!=EXPECTED or sha(dns/"Case1-train.mat")!=TRAIN:
        raise ValueError("source changed")
    meta=configuration(lib,cpu)
    meta.update(seed=SEED,harmonic=sha(BASE/"harmonic.cpp"),local={
        f:sha(HERE/f) for f in ("multirate.cpp","sampler.py","PLAN.md")})
    settings=out/"settings.json"
    if settings.exists():
        if load(settings)!=meta:
            raise ValueError("source or settings changed")
    else:
        publish(settings,meta)
    plans={(m,r):Sampler(lib,m,r) for m,r in TASKS}
    w=Grid(128).project(initial(dns))
    for p in plans.values():
        if p.call(w,50,DT):
            raise ValueError("warmup")
    for j in range(20):
        block(j,plans,dns,out,cache)
    for p in plans.values():
        p.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("lib",type=Path)
    p.add_argument("dns",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("cache",type=Path)
    p.add_argument("--cpu",type=int,required=True)
    args=p.parse_args()
    experiment(**vars(args))
