"""Small validation-only probes for designing a long-run method."""
import argparse
from pathlib import Path
import sys
from time import thread_time_ns
import numpy as np
HERE=Path(__file__).resolve().parent
SYS=HERE.parent/"kf256"
sys.path.insert(0,str(SYS))
from run_kf import Forecast,MODELS,lowpass,H,save,grid
from development import validation
from metrics import diagnostic,compare,shells,window,dot,FIELDS


def reference(folder,n,begin=100,span=60):
    return np.array([lowpass(validation(folder,t),n) for t in range(begin,begin+span+1)])


def average(series):
    a=np.array([list(diagnostic(w).values()) for w in series])
    return np.average(a,axis=0,weights=[.5]+[1.]*(len(series)-2)+[.5])


def pilot(kernel,reference,k):
    y=[reference[0].copy()]
    cpu=0.
    fail=0
    for _ in range((len(reference)-1)//5):
        start=thread_time_ns()
        fail=kernel.call(y[-1],k,5,H/k)
        cpu+=(thread_time_ns()-start)*1.e-9
        if fail:
            break
        y.extend(kernel.data[1:].copy())
    row=dict(n=kernel.n,model=kernel.m,k=k,attempts=len(y)-1,cpu_s=cpu,
             fail=fail,err_1=None,err_5=None,mean_E=None,mean_Z=None,**dict.fromkeys(FIELDS))
    if not fail:
        row.update(err_1=compare(y[1],reference[1])["vorticity"],
                   err_5=compare(y[5],reference[5])["vorticity"],**window(y,reference))
        row.update(dict(zip(FIELDS,average(y)/average(reference)-1)))
    return row


def main(lib,root,out):
    results=[]
    for n,k in ((32,64),(64,128)):
        ref=reference(root,n)
        for m in ("visible","ngm6","band","aligned","ngm4","bare"):
            kernel=Forecast(lib,n,m)
            r=pilot(kernel,ref,k)
            kernel.close()
            print(n,m,*(None if r[z] is None else round(r[z],5)
                for z in ("cpu_s","fail","err_1","mean_E","mean_Z","energy","enstrophy","tail_Z")),flush=True)
            results.append(r)
            save(out,results)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("lib","root","out"):
        p.add_argument(name,type=Path)
    main(**vars(p.parse_args()))
