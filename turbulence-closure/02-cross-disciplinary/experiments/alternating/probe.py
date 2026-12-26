"""Spatial operator error only, on the development split. No time propagation."""
import hashlib
import argparse
from pathlib import Path
import numpy as np
from design import N,Design,grid,support
from direct_color import extension,stress,exact
from contract import save
from schedule import lowpass
from development import validation

ORIGINS=(0,40,90,140,190,240,300,355)
PREFIX="a211204a6853ef05f57538dfa098f12afafec68ddb323688832216e35edef4d3"


def frames(root):
    h=hashlib.sha256((root/"validation.header").read_bytes())
    for t in range(0,500,4):
        h.update((root/f"frames-{t:03d}.raw").read_bytes())
    if h.hexdigest()!=PREFIX:
        raise ValueError("validation trajectory 0 only")
    for t in ORIGINS:
        yield t,lowpass(validation(root,t),N)


def probe(root):
    records=[]
    x,y,q,iq,_,filt=grid(N)
    for origin,w in frames(root):
        y0=w/filt
        for method in ("line","visible"):
            for rule in ("checker","oct68","oct70","oct72","oct80"):
                for aligned in ([False,True] if method=="line" else [False]):
                    p=Design(method,144,folded=method=="line",rule=rule,aligned=aligned)
                    z,f=extension(y0,p)
                    a,b=(stress(y0,p,c,z,f) for c in (0,1))
                    target=exact(y0,p,z,f)
                    ref=exact(y0,Design(method,144,folded=p.folded),z,f)
                    def rel(v,r):
                        return np.linalg.norm(v*r)/np.linalg.norm(ref*r)
                    mask=(q>0)&(q<32.5**2)
                    assert support(p,x,y)[mask].all()
                    for key,r in [("raw",np.sqrt(1.+(x>0))),
                                  ("filtered",np.sqrt(1.+(x>0))*filt),
                                  ("velocity",np.sqrt((1.+(x>0))*iq)*filt),
                                  ("shells",np.sqrt(1.+(x>0))*mask*filt)]:
                        data=dict(pair=rel(.5*(a+b)-target,r),alias=rel(.5*(a-b),r),
                                  clipping=rel(target-ref,r))
                        if data["pair"]>1e-12:
                            raise ArithmeticError("same-field cancellation failed")
                        records.append(dict(origin=origin,method=method,rule=rule,aligned=aligned,
                                            norm=key,**data))
    return records


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dev",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    rows=probe(args.dev)
    save(args.out,rows)
    for r in ("checker","oct68","oct70","oct72","oct80"):
        v=np.array([[a["alias"],a["clipping"]] for a in rows if
                    a["method"]=="line" and a["norm"]=="filtered" and a["rule"]==r and not a["aligned"]])
        print(r,"median",np.median(v,axis=0),"max",v.max(axis=0))
    print(len(rows),max(a["pair"] for a in rows))
