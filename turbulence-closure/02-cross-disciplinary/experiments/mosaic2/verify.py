"""FP64 untransposed solvers against FP32 device graphs. Never open a turbulence target."""
from pathlib import Path
import argparse
import gc
import numpy as np
from spec import methods,GRIDS,save,dump,manifest,MAIN
from pair import Pair,synthetic,reference
from engine import Alternating,cp


def compare(n,p):
    # 14 public steps in the first frame exercise a captured ten-step loop.
    v=synthetic(n)
    steps,every=28,14
    base=reference(v,p,steps,every)
    a=Alternating(n,p,frames=2)
    try:
        y=a.solve(v,steps,every)
        if not np.array_equal(y,a.solve(v,steps,every)):
            raise ValueError("non-reproducible history")
    finally:
        a.close()
    b=Alternating(n,p,frames=2,capture=False)
    calls=[]
    try:
        fn=b.nonlinear
        def count(state,s,out):
            calls.append(int(s))
            return fn(state,s,out)
        b.nonlinear=count
        q=b.solve(v,steps,every)
    finally:
        b.close()
    err=float(np.linalg.norm(y-base)/np.linalg.norm(base))
    if not err<4.e-5 or not np.array_equal(y,q) or len(calls)!=p.rhs(steps):
        raise ArithmeticError((p.label,n,err,len(calls),p.rhs(steps)))
    return dict(n=n,solver=p.label,steps=steps,rhs=len(calls),neg=calls.count(-1),
                rel=err,absolute=float(np.max(abs(y-base))),repeat=True,graph=True)


def fixed_shear(p):
    n=64
    v=np.zeros((n,n,1,2),np.float32)
    t=2.
    k=1000
    a=Alternating(n,p,frames=1,dt=t/k,viscosity=.05)
    try:
        y=a.solve(v,k,k)[0]
    finally:
        a.close()
    z=np.zeros_like(v,dtype=float)
    rate=.05*16+.1
    z[:,:,0,0]=-np.expm1(-rate*t)/rate*np.sin(8*np.pi*(np.arange(n)+.5)/n)
    err=float(np.linalg.norm(y-z)/np.linalg.norm(z))
    if not err<1.e-4:
        raise ArithmeticError((p.label,err))
    return err


def validate(path):
    path.mkdir(parents=True,exist_ok=True)
    rows=[]
    exact={}
    for n in GRIDS:
        for p in methods().values():
            if not isinstance(p,Pair):
                continue
            r=compare(n,p)
            print(n,p.label,r["rel"],r["rhs"],flush=True)
            rows.append(r)
            if n==64:
                exact[p.label]=fixed_shear(p)
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
    save(path/"fields.csv",rows)
    dump(path/"check.json",dict(code=manifest(),synthetic_cases=len(rows),shear_errors=exact,
         worst_relative=max(r["rel"] for r in rows),worst_shear=max(exact.values())))
    print("verified",len(rows),max(r["rel"] for r in rows),max(exact.values()),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("out",type=Path)
    validate(a.parse_args().out)
