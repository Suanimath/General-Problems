"""Forecast process reads one low-pass state per member, same identifiers as before."""
import json
import numpy as np
from contract import DT,GROUPS,read,digest,array_id
from competition import raw_source,initial,window
from fields import case_samples,ft,resize
from plan import MASTER,project

CASE="fc4a690c1b92ab1cd8fb7d3caa48a3949ebdb3f39fd44f43670326c88f442ffe"


def launch_fields(root,c):
    if c not in GROUPS:
        raise ValueError("unknown selection")
    if c.src=="kf":
        source,sha=raw_source(root/"kf",window("pressure") if c.split=="validate" else c)
        w,ids=initial(source,c)
    else:
        sha=digest(root/"dns"/"Case1-test.mat")
        if sha!=CASE:
            raise ValueError("incorrect Case 1 test archive")
        w=[]
        ids=[]
        for i,omega in case_samples(root/"dns",1,"test",c.ids()):
            full=resize(ft(omega),1024)
            full[0,0]=0.
            x=project(full,c.n)
            old=json.loads((MASTER/f"frame_{i:02d}"/"input.json").read_text())
            if (array_id(omega)!=old["info"]["raw_sha256"] or
                   array_id(full)!=old["info"]["spectrum_sha256"] or
                   array_id(x)!=old["w0_id"]):
                raise ValueError("different initial field")
            w.append(x)
            ids.append(dict(trajectory=i,raw=array_id(omega),input=array_id(x)))
        w=np.stack(w)
    if (w.shape!=(c.count,c.n,c.n//2+1) or w.dtype!=np.complex128
              or not np.isfinite(w).all() or [r["trajectory"] for r in ids]!=list(c.ids())):
        raise ValueError("invalid projection")
    return np.ascontiguousarray(w),ids,sha
