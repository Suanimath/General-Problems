"""Single-thread C++/FFTW time integration of the locked Case 1 problem."""
import ctypes as ct
import math
import os
from pathlib import Path
import sys
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np

HERE=Path(__file__).resolve().parent
ROLLOUT=HERE.parent/"rollout"
sys.path.insert(0,str(ROLLOUT))
from solver import Grid, Stepper, LES

MODES={"ngm4":2,"ngm6":3,"visible":0,"band":-1}
COST={"ngm4":18,"ngm6":25,"visible":10,
      "band":5+11*(200/192)**2*math.log(200)/math.log(192)}


def validate(x,n):
    if (x.shape!=(n,n//2+1) or x.dtype!=np.complex128 or not x.flags.c_contiguous
            or not np.isfinite(x).all() or x[0,0] or np.any(x[n//2]) or np.any(x[:,-1])):
        raise ValueError("expected normalized, finite rFFT with zero mean and Nyquists")


class Engine:
    """One reusable plan per method. The internal trajectory is overwritten on reuse."""
    def __init__(self,lib,name,n=LES):
        self.n=n
        self.name=name
        self.lib=ct.CDLL(str(Path(lib).resolve()))
        i,d,p=ct.c_int,ct.c_double,ct.c_void_p
        self.lib.make_engine.argtypes=[i,i]
        self.lib.make_engine.restype=p
        self.lib.free_engine.argtypes=[p]
        self.lib.free_engine.restype=None
        self.lib.eval_engine.argtypes=[p,p,p,p,p]
        self.lib.eval_engine.restype=None
        self.lib.run_engine.argtypes=[p,p,p,d,i]
        self.lib.run_engine.restype=i
        self.ptr=self.lib.make_engine(n,MODES[name])
        if not self.ptr:
            raise ValueError("invalid plan or memory allocation failure")
        self.fields=np.empty((6,n,n//2+1),np.complex128)
        self.address=self.fields.ctypes.data

    def op(self,w):
        validate(w,self.n)
        if not self.ptr:
            raise ValueError("closed plan")
        a=np.empty_like(w)
        s=np.empty_like(w)
        coeff=np.zeros(2,dtype=np.float64)
        self.lib.eval_engine(self.ptr,w.ctypes.data,a.ctypes.data,s.ctypes.data,coeff.ctypes.data)
        return a,s,coeff

    def call(self,w,steps,dt):
        validate(w,self.n)
        if not self.ptr or steps<=0 or steps%5 or steps>=2**31 or not 0.<dt<1:
            raise ValueError("invalid schedule")
        if np.shares_memory(w,self.fields):
            raise ValueError("input cannot alias output")
        return self.lib.run_engine(self.ptr,w.ctypes.data,self.address,dt,int(steps))

    def close(self):
        if getattr(self,"ptr",None):
            self.lib.free_engine(self.ptr)
            self.ptr=None

    def __del__(self):
        self.close()


def discrepancy(g,w,expected):
    v=w-expected
    return np.sqrt(g.dot(v,v)/max(g.dot(expected,expected),1.e-30))


def compare(lib,name,w,steps,dt):
    n=w.shape[0]
    g=Grid(n,backend="fftw")
    plan=Engine(lib,name,n)
    solver=Stepper(g,name,dt,"E1")
    w0=w.copy()
    a,s,params=plan.op(w)
    f,b=solver.op(w)
    err=dict(advection=discrepancy(g,a,f),sgs=discrepancy(g,s,b),mu=0.,nu=0.)
    if name=="band":
        rec=solver.op.ring.last
        err.update(mu=abs(params[0]-rec["mu"]),nu=abs(params[1]-rec["nu"]))
    if plan.call(w,steps,dt) or not np.array_equal(w,w0):
        raise ArithmeticError("failed or changed its initial state")
    values=[w]
    for step in range(1,steps+1):
        w=solver.advance(w)[0]
        if step%(steps//5)==0:
            values.append(w)
    err["trajectory"]=max(discrepancy(g,u,v) for u,v in zip(plan.fields,values,strict=True))
    plan.close()
    if not np.isfinite(list(err.values())).all() or max(err.values())>1.e-8:
        raise ArithmeticError((name,steps,dt,err))
    return err
