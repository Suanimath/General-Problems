"""Python binding and verification for the rotation-harmonic NGM."""
import argparse
import ctypes as ct
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"fused"
sys.path.insert(0,str(BASE))
from engine import Engine,Grid,MODES,LES,validate,discrepancy
from solver import initial
from run import save_rows
import numpy as np


class Harmonic:
    def __init__(self,lib,method,n=LES):
        if method not in ("ngm4","ngm6"):
            raise ValueError(method)
        self.name=method
        self.lib=ct.CDLL(str(Path(lib).resolve()))
        self.n=n
        p,i,d=ct.c_void_p,ct.c_int,ct.c_double
        self.lib.make_harmonic.argtypes=[i,i]
        self.lib.make_harmonic.restype=p
        self.lib.free_harmonic.argtypes=[p]
        self.lib.free_harmonic.restype=None
        self.lib.eval_harmonic.argtypes=[p,p,p,p]
        self.lib.eval_harmonic.restype=None
        self.lib.run_harmonic.argtypes=[p,p,p,d,i]
        self.lib.run_harmonic.restype=i
        self.ptr=self.lib.make_harmonic(n,MODES[method])
        if not self.ptr:
            raise ValueError("plan failure")
        self.fields=np.empty((6,n,n//2+1),np.complex128)
        self.address=self.fields.ctypes.data

    def op(self,w):
        validate(w,self.n)
        if not self.ptr:
            raise ValueError("closed plan")
        a,s=np.empty_like(w),np.empty_like(w)
        self.lib.eval_harmonic(self.ptr,w.ctypes.data,a.ctypes.data,s.ctypes.data)
        return a,s

    def call(self,w,steps,dt):
        validate(w,self.n)
        if not self.ptr or steps<=0 or steps%5 or steps>=2**31 or not 0.<dt<1:
            raise ValueError("invalid schedule")
        if np.shares_memory(w,self.fields):
            raise ValueError("input and output must be disjoint")
        return self.lib.run_harmonic(self.ptr,w.ctypes.data,self.address,dt,int(steps))

    def close(self):
        if getattr(self,"ptr",None):
            self.lib.free_harmonic(self.ptr)
            self.ptr=None

    def __del__(self):
        self.close()


def check(lib,w,method,k,dt):
    g=Grid(len(w))
    spin=Harmonic(lib,method,len(w))
    original=Engine(lib,method,len(w))
    saved=w.copy()
    a,s=spin.op(w)
    b,t,_=original.op(w)
    for plan in (spin,original):
        if plan.call(w,k,dt) or not np.array_equal(w,saved):
            raise ValueError("integration failure")
    dif=dict(adv=discrepancy(g,a,b),sgs=discrepancy(g,s,t),
             trajectory=max(discrepancy(g,u,v) for u,v in
                            zip(spin.fields,original.fields,strict=True)))
    for key,v in dif.items():
        if not v<1.e-8:
            raise ValueError((key,v))
    for plan in (spin,original):
        plan.close()
    return dif


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("library",type=Path)
    p.add_argument("dns",type=Path)
    p.add_argument("out",type=Path)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    w=Grid(128).project(initial(opt.dns))
    rows=[]
    for m in ("ngm4","ngm6"):
        for k,dt in ((500,.0005),(35,.000125)):
            record=dict(method=m,steps=k,dt=dt,**check(opt.library,w,m,k,dt))
            print(record,flush=True)
            rows.append(record)
    save_rows(opt.out/"training.csv",rows)
