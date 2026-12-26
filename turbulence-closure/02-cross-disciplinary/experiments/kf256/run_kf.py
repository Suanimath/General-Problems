"""Blind KF256 forecasts. Predictions use only the initial low-pass state."""
import argparse
import ctypes as ct
from pathlib import Path
import os
import json
import platform
from time import perf_counter_ns,thread_time_ns
import sys
import hashlib
import csv

import numpy as np
from scipy import fft
from download import verify,NAME
HERE=Path(__file__).resolve().parent
POINT=HERE.parent/"public_dns"
sys.path.insert(0,str(POINT))
from fields import resize,grid

MODELS={"bare":1,"ngm4":2,"ngm6":3,"visible":0,"band":-1,"aligned":-2}
GRIDS=(64,32)
ORIGINS=(0,250)
COUNT=30
STEPS=190
H=570*(2*np.pi/256)*.5/7
SEED=630000
REFINE=(0,14,29)
SUPPORT=("flow.cpp","run_kf.py","download.py","PLAN.md","../multirate/multirate.cpp",
         "../harmonic/harmonic.cpp","../fused/advance.cpp","../public_dns/fields.py")


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def array_id(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def save(path,rows):
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",newline="") as out:
        w=csv.DictWriter(out,fieldnames=rows[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp,path)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def open_record(root):
    path=root/NAME
    ident=verify(path)
    x=np.load(path,mmap_mode="r",allow_pickle=False)
    if x.shape!=(COUNT,500,256,256) or x.dtype!=np.dtype("<f4") or not x.flags.c_contiguous:
        raise ValueError("unexpected KF256 format")
    return x,ident


def lowpass(frame,n):
    # [x,y] real archive -> [y,x] for our pseudo-spectral kernels.
    w=fft.rfft2(np.ascontiguousarray(frame.T,dtype=np.float64),norm="forward",workers=1)
    w[0,0]=0
    return np.ascontiguousarray(resize(w,n)*grid(n)[-1])


def cost(m,n):
    f=(25/24)**2*np.log(25*n/16)/np.log(3*n/2)
    return float({"bare":5,"ngm4":15,"ngm6":19,"visible":5,"band":11*f,"aligned":11*f}[m])


def tasks(i,j,n):
    jobs=[(m,STEPS,5) for m in MODELS]
    if n==64 and i in REFINE:
        jobs.extend((m,2*STEPS,1) for m in MODELS)
    np.random.default_rng(SEED+n*1000+2*i+j).shuffle(jobs)
    return jobs


class Forecast:
    def __init__(self,lib,n,m):
        if n not in GRIDS or m not in MODELS:
            raise ValueError("unknown model or resolution")
        self.n=n
        self.m=m
        self.lib=ct.CDLL(str(lib.resolve()))
        i,p,d=ct.c_int,ct.c_void_p,ct.c_double
        self.lib.make_kf.argtypes=[i,i]
        self.lib.make_kf.restype=p
        self.lib.free_kf.argtypes=[p]
        self.lib.free_kf.restype=None
        self.lib.run_kf.argtypes=[p,p,p,i,i,d]
        self.lib.run_kf.restype=i
        self.lib.eval_kf.argtypes=[p,p,p]
        self.lib.eval_kf.restype=None
        self.ptr=self.lib.make_kf(n,MODELS[m])
        if not self.ptr:
            raise ValueError("failed to construct solver")
        self.data=np.empty((6,n,n//2+1),dtype=np.complex128)

    def check(self,w):
        if (not self.ptr or w.shape!=(self.n,self.n//2+1) or w.dtype!=np.complex128
            or not w.flags.c_contiguous or not np.isfinite(w).all()
            or w[0,0] or np.any(w[:,self.n//2]) or np.any(w[self.n//2])
            or np.shares_memory(w,self.data)):
            raise ValueError("invalid Fourier inputs")

    def rhs(self,w):
        self.check(w)
        out=np.empty_like(w)
        self.lib.eval_kf(self.ptr,w.ctypes.data,out.ctypes.data)
        return out

    def call(self,w,k,frames,dt):
        self.check(w)
        if not (0<k<10**6 and 0<frames<=5 and 0.<dt<1.):
            raise ValueError("invalid step")
        return self.lib.run_kf(self.ptr,w.ctypes.data,self.data.ctypes.data,k,frames,dt)

    def close(self):
        if getattr(self,"ptr",None):
            self.lib.free_kf(self.ptr)
            self.ptr=None

    def __del__(self):
        self.close()


def name(i,j,n):
    return f"n{n:02d}-tr{i:02d}-j{j}"


def run_block(plans,i,j,n,frame,out,cache):
    ident=name(i,j,n)
    result=out/(ident+".csv")
    file=cache/(ident+".npz")
    if result.is_file():
        if not file.is_file():
            raise ValueError("missing predictions for archived times")
        return
    w=lowpass(frame,n)
    raw_id=array_id(frame)
    initial=array_id(w)
    archive,rows={},[]
    for pos,(m,k,nf) in enumerate(tasks(i,j,n)):
        solver=plans[m]
        key=f"{m}_{k}"
        dt=H/k
        wall=perf_counter_ns()
        cpu=thread_time_ns()
        fail=solver.call(w,k,nf,dt)
        t=thread_time_ns()-cpu
        elapsed=perf_counter_ns()-wall
        if array_id(w)!=initial:
            raise ArithmeticError("solver changed initial condition")
        pred=""
        if fail==0:
            a=solver.data[:nf+1].copy()
            if not np.array_equal(a[0],w) or not np.isfinite(a).all():
                raise ArithmeticError("inconsistent or nonfinite output")
            pred=array_id(a)
            archive[key]=a
        rows.append(dict(n=n,trajectory=i,origin=ORIGINS[j],slot=pos,model=m,steps=k,
                         frames=nf,dt=dt,fft_units=cost(m,n)*k*5*nf,failed_step=fail,
                         cpu_ms=t/1.e6,wall_ms=elapsed/1.e6,raw=raw_id,input=initial,pred=pred))
    np.savez(file,**archive)
    save(result,rows)
    print(ident,"fails",sum(bool(x["failed_step"]) for x in rows),"CPU",
          round(sum(x["cpu_ms"] for x in rows)/1000,3),flush=True)


def run(lib,root,out,cache,cpu):
    os.sched_setaffinity(0,{cpu})
    x,sha=open_record(root)
    for directory in out,cache:
        directory.mkdir(parents=True,exist_ok=True)
    info=dict(source=sha,api="Zenodo 14801580",file=NAME,binary=digest(lib),
              numpy=np.__version__,python=platform.python_version(),platform=platform.platform(),
              cpu=cpu,seed=SEED,time_interval=H,code={f:digest(HERE/f) for f in SUPPORT})
    file=out/"run.json"
    if file.is_file():
        if json.loads(file.read_text())!=info:
            raise ValueError("archive settings changed")
    else:
        file.write_text(json.dumps(info,sort_keys=True,indent=2)+"\n")
    for n in GRIDS:
        plans={m:Forecast(lib,n,m) for m in MODELS}
        w=lowpass(np.random.default_rng(77).normal(size=(256,256)),n)
        for solver in plans.values():
            if solver.call(w,12,1,H/STEPS):
                raise ArithmeticError("warmup failure")
        for i in range(COUNT):
            for j,t in enumerate(ORIGINS):
                run_block(plans,i,j,n,x[i,t],out,cache)
        for solver in plans.values():
            solver.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for item in ("lib","root","out","cache"):
        p.add_argument(item,type=Path)
    p.add_argument("--cpu",type=int,required=True)
    run(**vars(p.parse_args()))
