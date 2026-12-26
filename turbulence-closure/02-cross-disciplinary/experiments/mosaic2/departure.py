"""Independent synthetic experiments. No Mosaic fields, no device, no test inference."""
from dataclasses import replace
from pathlib import Path
import json
import argparse
import numpy as np
from pair import Pair,reference,synthetic,step_size,TAPS


def order():
    v=1.9*synthetic(32)
    p=Pair("example",cap=0.)
    def sol(q,n):
        return reference(v,q,n,n,dt=.4/n,fields=True)[0]
    z=sol(replace(p,rule="exact"),400)
    a=[]
    for q in (p,replace(p,scheme="wide"),replace(p,rule="biased"),replace(p,rule="exact")):
        e=[float(np.linalg.norm(sol(q,n)-z)/np.linalg.norm(z)) for n in (20,40,80,160)]
        a.append(dict(scheme=q.scheme,rule=q.rule,relative=e,
                  observed=np.log2(np.array(e[:-1])/e[1:]).tolist()))
    return a


def stress(n):
    x=synthetic(n)
    # Smooth vector with superimposed forced shear and faster turnover.
    x=x*2.1
    j=2*np.pi*(np.arange(n)+.5)/n
    x[:,:,0,0]+=2.1*np.sin(4*j)
    x*=4.75/np.max(np.linalg.norm(x,axis=-1))
    p=Pair("example")
    def sol(q):
        k=round(1/step_size(n))
        with np.errstate(over="ignore",invalid="ignore"):
            return reference(x,q,4*k,k)
    z=sol(replace(p,rule="exact",cap=0.))
    out=[]
    for q in (p,replace(p,cap=.115),replace(p,cap=0.),replace(p,width=.9),
              replace(p,scheme="wide"),replace(p,mapping="symmetric"),
              replace(p,scheme="wide",rule="grid",side=20,halves=1),
              replace(p,rule="biased"),replace(p,rule="exact")):
        y=sol(q)
        ok=bool(np.isfinite(y).all())
        valid=bool(np.isfinite(z).all())
        e=[float(np.linalg.norm(a-b)/np.linalg.norm(b)) if np.isfinite(a).all()
                and np.isfinite(b).all() else None for a,b in zip(y,z)]
        row=dict(n=n,method=vars(q),finite=ok,max_speed=float(np.max(
                np.linalg.norm(y,axis=-1))) if ok else None,ref_ok=valid,relative=e)
        out.append(row)
        print(n,q.scheme,q.rule,q.cap,q.width,ok,e[-1],flush=True)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(dict(order=order(),stress=stress(32)+stress(64)),indent=2,
                                      allow_nan=False)+"\n")
