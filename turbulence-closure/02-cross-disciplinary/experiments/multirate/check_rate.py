"""Independent step-by-step comparison in spectral coordinates."""
from sampler import (Sampler,DT,STEPS,Grid,TASKS,initial,save_rows,discrepancy)
from online import stepper
from solver import Stepper
import numpy as np
from pathlib import Path
import argparse


def protect(g,w,total):
    k=g.h
    v=w/g.g
    u=total/g.g
    d=g.q*(np.maximum(abs(g.x),abs(g.y))/k)**4*v
    rows=[v,(4*k*k*g.iq-1)*v]
    gamma=0.
    for r in rows:
        if g.dot(r,d)>0:
            gamma=max(gamma,g.dot(r,u)/g.dot(r,d))
    return g.g*(u-gamma*d),gamma


def direct(w,m,rule,steps):
    g=Grid(len(w),backend="fftw")
    engine=stepper(g,m) if m=="aligned" else Stepper(g,m,DT,"E1")
    log=[w.copy()]
    history=[]
    a_old=None
    violation=0.
    for t in range(steps):
        if rule=="every" or t in (1,2) or t%4==0:
            a,s=engine.op(w)
            history=(history+[(t,s.copy())])[-2:]
        else:
            a=engine.op.products.evaluate(w)[0]
            (ib,sb),(ia,sa)=history
            s=sa+(t-ia)/(ia-ib)*(sa-sb) if rule=="linear" else sa
            if m in ("band","aligned"):
                s=protect(g,w,a+s)[0]-a
        if m in ("band","aligned"):
            v=w/g.g
            for test in (v,(4*g.h**2*g.iq-1)*v):
                z=(a+s)/g.g
                violation=max(violation,g.dot(z,test)/np.sqrt(max(1.e-28,g.dot(z,z)*g.dot(test,test))))
        adv=a if a_old is None else 1.5*a-.5*a_old
        w=(engine.rhs*w+DT*(adv+s+g.force))/engine.lhs
        a_old=a.copy()
        if (t+1)%(steps//5)==0:
            log.append(w.copy())
    return log,violation


def compare(lib,w,steps):
    g=Grid(len(w))
    for m,r in TASKS:
        e=Sampler(lib,m,r,len(w))
        before=w.copy()
        if e.call(w,steps,DT) or not np.array_equal(w,before):
            raise ArithmeticError((m,r))
        ref,v=direct(w,m,r,steps)
        worst=max(discrepancy(g,a,b) for a,b in zip(e.fields,ref,strict=True))
        if not worst<1.e-8 or not v<1.e-9:
            raise ArithmeticError((m,r,worst,v))
        row=dict(model=m,rule=r,steps=steps,max_rel=worst,reference_excess=v)
        print(row,flush=True)
        yield row
        e.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("lib",type=Path)
    p.add_argument("dns",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    w=Grid(128).project(initial(args.dns))
    save_rows(args.out,list(compare(args.lib,w,STEPS)))
