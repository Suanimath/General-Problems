"""Engineering pilot on validation track 0 only, no test or training files."""
import argparse
from pathlib import Path
from time import thread_time_ns
import numpy as np
from run_kf import Forecast,GRIDS,MODELS,STEPS,H,lowpass,save
from metrics import compare,window,diagnostic


def validation(folder,t):
    if not 0<=t<500:
        raise ValueError(t)
    p=folder/f"frames-{4*(t//4):03d}.raw"
    return np.fromfile(p,offset=t%4*256**2*4,count=256**2,dtype="<f4").reshape((256,256))


def run(lib,root,out):
    rows=[]
    for n in GRIDS:
        actual=np.array([lowpass(validation(root,i),n) for i in range(250,256)])
        for method in MODELS:
            plan=Forecast(lib,n,method)
            w=actual[0].copy()
            c=thread_time_ns()
            fail=plan.call(w,STEPS,5,H/STEPS)
            elapsed=(thread_time_ns()-c)/1.e9
            row=dict(n=n,method=method,fail=fail,cpu_s=elapsed)
            if not fail:
                row.update(compare(plan.data[1],actual[1]),**window(plan.data,actual))
                row["end_Z"]=diagnostic(plan.data[-1])["enstrophy"]
                row["ref_Z"]=diagnostic(actual[-1])["enstrophy"]
            rows.append(row)
            print(n,method,"failed at",fail,"cpu",round(elapsed,3),
                  *(round(row[k],6) for k in ("vorticity","mean_E","mean_Z") if k in row),flush=True)
            plan.close()
    keys=dict.fromkeys(k for r in rows for k in r)
    save(out,[{**keys,**r} for r in rows])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for item in ("lib","root","out"):
        p.add_argument(item,type=Path)
    run(**vars(p.parse_args()))
