"""Shared single-threaded FFTW kernels and validation runs for the long tests."""
import argparse
import ctypes as ct
from pathlib import Path
from time import thread_time_ns,perf_counter_ns
import numpy as np
from pilot import (HERE,SYS,MODELS,Forecast,validation,grid,lowpass,H,save,pilot,reference)
from run_kf import cost

METHODS={**MODELS,"fast":-3,"stage":-4,"balance":-5,"ring":-6,"leith":4,"jh":5,"exponential":6}
STATS=("steps_done","rescales","min_factor","capped_stages","excess","peak")


def work(m,n):
    """Per full step in equivalent 3N/2 real FFTs, excluding pointwise work."""
    if m in MODELS:
        return 5*cost(m,n)
    if m in ("fast","stage","ring"):
        return (45 if m=="stage" else 29)*cost("band",n)/11
    return 25.


class Climate:
    def __init__(self,lib,n,m,cells=2,nu=.001,axis=1,tail=.5):
        self.n=n
        self.m=m
        self.cells=cells
        self.nu=nu
        self.axis=axis
        self.tail=tail
        self.lib=ct.CDLL(str(Path(lib).resolve()))
        i,d,p=ct.c_int,ct.c_double,ct.c_void_p
        self.lib.make_climate.argtypes=[i,i,d,d,i,d]
        self.lib.make_climate.restype=p
        self.lib.free_climate.argtypes=[p]
        self.lib.free_climate.restype=None
        self.lib.climate_eval.argtypes=[p,p,p]
        self.lib.climate_eval.restype=None
        self.lib.climate_run.argtypes=[p,p,p,i,i,d,p]
        self.lib.climate_run.restype=i
        self.ptr=self.lib.make_climate(n,METHODS[m],cells,nu,axis,tail)
        if not self.ptr:
            raise ValueError("solver creation failed")
        self.shape=(n,n//2+1)
        self.data=np.empty((0,*self.shape),dtype=np.complex128)
        self.stats=np.zeros(len(STATS),np.float64)

    def check(self,w):
        if (not self.ptr or w.shape!=self.shape or w.dtype!=np.complex128
                or not w.flags.c_contiguous or not np.isfinite(w).all() or w[0,0]
                or np.any(w[:,self.n//2]) or np.any(w[self.n//2])
                or np.shares_memory(w,self.data)):
            raise ValueError("invalid vorticity spectrum")

    def rhs(self,w):
        self.check(w)
        out=np.empty_like(w)
        self.lib.climate_eval(self.ptr,w.ctypes.data,out.ctypes.data)
        return out

    def call(self,w,k,frames,dt):
        self.check(w)
        if not (0<k<=10000 and 0<frames<=500 and 0.<dt<1.):
            raise ValueError("invalid schedule")
        if len(self.data)!=frames+1:
            self.data=np.empty((frames+1,*self.shape),dtype=np.complex128)
        return self.lib.climate_run(self.ptr,w.ctypes.data,self.data.ctypes.data,
                                    k,frames,dt,self.stats.ctypes.data)

    def measure(self,w,k,frames,dt):
        start=perf_counter_ns()
        tick=thread_time_ns()
        failure=self.call(w,k,frames,dt)
        cpu=thread_time_ns()-tick
        wall=perf_counter_ns()-start
        return dict(failed_step=failure,cpu_s=cpu/1.e9,wall_s=wall/1.e9,
                    **dict(zip(STATS,self.stats,strict=True)))

    def close(self):
        if getattr(self,"ptr",None):
            self.lib.free_climate(self.ptr)
            self.ptr=None

    def __del__(self):
        self.close()


def validate(lib,root,out):
    results=[]
    for n,k in ((32,64),(64,128)):
        ref=reference(root,n)
        for tag,m,c in [("fast","fast",.5),("stage","stage",.5),("ring","ring",.5),
                         ("balance","balance",.5),("jh","jh",.5),("leith","leith",.5),
                         ("exp","exponential",.5),("fast025","fast",.25),("fast075","fast",.75)]:
            kernel=Climate(lib,n,m,tail=c)
            row=pilot(kernel,ref,k)
            row.update(test=tag,tail=c)
            print(n,tag,*(None if row[z] is None else round(row[z],6)
                for z in ("cpu_s","fail","err_1","mean_E","mean_Z","energy","enstrophy","tail_Z")),flush=True)
            kernel.close()
            results.append(row)
            save(out,results)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("lib","root","out"):
        p.add_argument(name,type=Path)
    validate(**vars(p.parse_args()))
