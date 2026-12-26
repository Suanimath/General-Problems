"""Synthetic graphs, direct tensor oracle, repeated passes, and dispatch checks."""
import argparse
import gc
from pathlib import Path
import numpy as np
from spec import methods,GRIDS,save,dump,manifest
from stress import Shape,cpu,synthetic
from engine import Engine,Momentum,cp


def test(n,p):
    v=synthetic(n)
    v[...,0]+=.24
    v[...,1]-=.17
    y=cpu(v,p,28,14)
    z=[]
    for cap in (True,False):
        a=Engine(n,p,frames=2,capture=cap)
        try:
            if not isinstance(a,Momentum):
                raise TypeError("solver dispatch")
            calls=[]
            if not cap:
                # Trace every actual 2-D real transform across the four plans.
                def track(fn,k):
                    def f(src,dst):
                        calls.append(k)
                        return fn(src,dst)
                    return f
                for k in ("initial_fft","back","forward","final_fft"):
                    setattr(a,k,track(getattr(a,k),k))
            out=a.solve(v,28,14)
            if cap and not np.array_equal(out,a.solve(v,28,14)):
                raise ValueError("device history did not reset")
            if not cap and calls!=["initial_fft"]+["back","forward"]*p.rhs(28)+["final_fft"]:
                raise ArithmeticError((p.label,n,calls[:12]))
            z.append(out)
        finally:
            a.close()
    err=float(np.linalg.norm(z[0]-y)/np.linalg.norm(y))
    if not err<4.e-5 or not np.array_equal(*z):
        raise ArithmeticError((n,p.label,err))
    return dict(n=n,solver=p.label,rhs=p.rhs(28),rel=err,
                absolute=float(np.max(abs(z[0]-y))),repeat=True,graph=True)


def shear(p):
    t,n,steps=2.,64,1000
    x=np.zeros((n,n,1,2),np.float32)
    rate=.1+.05*16
    y=np.zeros_like(x,dtype=float)
    y[:,:,0,0]=-np.expm1(-rate*t)*np.sin(8*np.pi*(np.arange(n)+.5)/n)/rate
    a=Engine(n,p,frames=1,dt=t/steps,viscosity=.05)
    try:
        z=a.solve(x,steps,steps)[0]
    finally:
        a.close()
    err=float(np.linalg.norm(z-y)/np.linalg.norm(y))
    if not err<1.e-4:
        raise ArithmeticError((p.label,err))
    return err


def validate(folder):
    folder.mkdir(parents=True,exist_ok=True)
    rows=[]
    exact={}
    for n in GRIDS:
        for p in methods().values():
            if not isinstance(p,Shape):
                continue
            r=test(n,p)
            print(n,p.label,r["rel"],r["rhs"],flush=True)
            rows.append(r)
            if n==64:
                exact[p.label]=shear(p)
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
    save(folder/"fields.csv",rows)
    dump(folder/"check.json",dict(code=manifest(),synthetic_cases=len(rows),shear_errors=exact,
         worst_relative=max(r["rel"] for r in rows),worst_shear=max(exact.values())))
    print("verified",len(rows),max(r["rel"] for r in rows),max(exact.values()),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    validate(p.parse_args().folder)
