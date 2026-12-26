"""Development only: ten spaced windows of a single KF256 validation record."""
from pathlib import Path
import argparse
import numpy as np
from batch import Batch,work
from run_kf import lowpass,save
from development import validation
from metrics import shells,compare,rel

STUDY=(("ngm6",.5),("visible",.5),("band",.5),("ngm4",.5),
       ("leith",.5),("jh",.5),("exponential",.5),("ring",.5),("balance",.5),
       ("fast",.5),("line",.5),("line",.25),("line",.75),("line",1.),("fast",.75))


def measure(y):
    data=[]
    for w in y:
        data.append(np.array([shells(z) for z in w]))
    series=np.array(data)
    return np.mean(.5*(series[1:]+series[:-1]),axis=0)


def metrics(y,t):
    K=len(y[0,0])//2
    a,b=map(measure,(y,t))
    e0,z0=(a.mean(axis=0).sum(axis=1)/b.mean(axis=0).sum(axis=1))-1
    h0=(a.mean(axis=0)[1,1+K//2:].sum()/b.mean(axis=0)[1,1+K//2:].sum())-1
    e,z=a[:,:,1:K+1],b[:,:,1:K+1]
    def dist(x,v):
        return np.sqrt(np.mean(np.log(x/v)**2,axis=-1))
    err=np.mean(rel(e,z),axis=0)
    spec=rel(e.mean(axis=0),z.mean(axis=0))
    log=dist(e[:,0],z[:,0]).mean()
    ls=dist(e[:,0].mean(axis=0),z[:,0].mean(axis=0))
    v=np.mean([compare(a,b)["vorticity"] for a,b in zip(y[1],t[1])])
    return dict(omega=v,log=log,pooled_log=ls,E=err[0],Z=err[1],
                pooled_E=spec[0],pooled_Z=spec[1],energy=e0,enstrophy=z0,high_Z=h0)


def solve(root,out):
    results=[]
    ids=tuple(range(0,500,50))
    for n in (32,64):
        t=np.array([[lowpass(validation(root,i+h),n) for i in ids] for h in range(41)])
        for m,tail in STUDY:
            sim=Batch(n,m,len(ids),2*n,tail=tail)
            y,o,times=sim.run(t[0],40)
            sim.close()
            missing=np.sum(o[:,5]>0)
            row=dict(n=n,model=m,tail=tail,failed=missing,**times,fft_step=work(m,n),
                     limited=int(o[:,7].sum()),capped=int(o[:,9].sum()))
            if not missing:
                row.update(metrics(y,t))
            results.append(row)
            keys=dict.fromkeys(k for r in results for k in r)
            save(out,[{**keys,**r} for r in results])
            print(n,m,tail,missing,*(round(row.get(k,999.),5)
                  for k in ("device_s","omega","log","pooled_log","pooled_E","pooled_Z","high_Z")),
                  flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for a in ("root","out"):
        p.add_argument(a,type=Path)
    solve(**vars(p.parse_args()))
