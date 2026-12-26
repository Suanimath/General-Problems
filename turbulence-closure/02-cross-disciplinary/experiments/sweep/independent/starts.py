"""Reproduce both bit patterns of the first downloaded field from the same input."""
import json
from pathlib import Path
import sys
import numpy as np
from sweep_fields import Harmonics,members
from sweep_contract import PROJECT,array_id,ensure,registration,rows,seal


def check(root,key):
    w,jobs,cfg=registration(key)
    folder=PROJECT/"results"/key
    run,_=seal(folder,cfg)
    grid=Harmonics(w.n,w.cells)
    v=np.stack([grid.fingerprint_input(raw[0]) for _,raw in members(root/"kf",w,run["source"])])
    ensure(array_id(v)==run["input"],"different uploaded array")
    # Gaussian deconvolution (fixed division then multiplication) precedes sampling.
    x=np.arange(w.n,dtype=float)
    q=np.add.outer(np.minimum(x,w.n-x)**2,np.arange(1+w.n//2,dtype=float)**2)
    g=np.exp(-q*(w.cells*2*np.pi/w.n)**2/24.)
    a=v.view(np.float64).reshape((*v.shape,2))
    b=(a*(1./g[...,None]))*g[...,None]
    z=b.view(np.complex128)[...,0]
    delta=np.linalg.norm(z-v,axis=(1,2))/np.linalg.norm(v,axis=(1,2))
    ensure(delta.max()<1.e-14,"excess roundoff in input roundtrip")
    groups={"direct":[],"deconvolved":[]}
    ids=dict(direct=array_id(v),deconvolved=array_id(z))
    for row in rows(folder/"times.csv"):
        if int(row["block"]):
            continue
        name=row["tag"]
        kind=("direct" if jobs[name]["model"] in {"smag","dynamic","sdmm2","ngmr","ngm4","ngm6"}
              else "deconvolved")
        ensure(row["first"]==ids[kind],(name,kind,row["first"],ids[kind]))
        groups[kind].append(name)
    ensure(sorted(sum(groups.values(),[]))==sorted(jobs),"missing batch")
    return dict(start=ids,methods={k:sorted(v) for k,v in groups.items()},
                max_relative=float(delta.max()),max_absolute=float(np.max(abs(z-v))))


if __name__=="__main__":
    print(json.dumps({k:check(Path(sys.argv[1]),k) for k in ("pressure","late")},
                     ensure_ascii=False,indent=2,sort_keys=True))
