"""Fixed finite-dimensional synthetic convergence and exact set certificates."""
from dataclasses import replace
import argparse
from pathlib import Path
import numpy as np
from spec import dump,GRIDS
from stress import Shape,geometry,synthetic,cpu


def example(n,scale):
    p=Shape("octagon",side=scale)
    m,_=p.layout(n)
    x,y,keep,*_=geometry(n,p,.32/n)
    disk=geometry(n,replace(p,support="disk"),.32/n)[2]
    slots=((x%m)*m+(y%m))[keep]
    margin=2*m-3*(abs(x)+abs(y))[keep].max()
    if (not np.all(~disk|keep) or margin<=0 or
        len(slots)!=len(np.unique(slots)) or np.any((2*np.maximum(abs(x),abs(y))>=m)&keep)):
        raise ValueError("incorrect phase support")
    return dict(n=n,m=m,octagon=keep.sum(),circle=disk.sum(),minimum_margin=margin)


def trial():
    n=32
    v=1.8*synthetic(n)
    p=Shape("octagon")
    def solve(q,l):
        return cpu(v,q,l,l,dt=.4/l,fields=True)[0]
    ref=solve(replace(p,rule="exact"),480)
    rows=[]
    for rule in ("interlace","exact","biased"):
        e=[float(np.linalg.norm(solve(replace(p,rule=rule),k)-ref)/np.linalg.norm(ref))
              for k in (20,40,80,160)]
        rows.append(dict(rule=rule,relative=e,observed=np.log2(np.array(e[:-1])/e[1:]).tolist()))
    return rows


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    dump(ap.parse_args().out,dict(grids=[example(n,k) for n in GRIDS for k in (14,15,16)],
                                  rates=trial()))
