"""Fit diagnostics for the development trajectory. No independent forecasts here."""
from pathlib import Path
from argparse import ArgumentParser
import numpy as np
from transfer import save
from contour import weights
WINDOWS={"spin":slice(10),"early":slice(10,255),"late":slice(255,500),"all":slice(10,500)}


def methods(tables,n):
    k=n//2
    power=tables[:,0]
    x,y=np.indices((k,k))
    q=x*x+y*y
    M=(power.sum(axis=(1,2)))[:,None,None]
    M1=((power*q).sum(axis=(1,2)))[:,None,None]
    M2=((power*q*q).sum(axis=(1,2)))[:,None,None]
    S=np.sqrt(M)
    w,b=weights(x,k)
    jh=np.sqrt(M2)/(k**6*(1.-.95/np.log(k)))*q*(q-.95*M1/M)
    edge=power*S*w
    return {"edge":edge,"box":power*S*(x>=.875*k),
            "isotropic":power*S*(q/k**2)**3,"jh":power*jh,
            "leith":power*q*np.sqrt(M1)/(np.sqrt(2.)*k)**3}


def compare(a,b):
    u=a.mean(axis=0)
    v=b.mean(axis=0)
    x=a.sum(axis=1)
    y=b.sum(axis=1)
    rel=lambda p,q:float(np.linalg.norm(p-q)/np.linalg.norm(q))
    return dict(budget=x.mean(),target=y.mean(),bias=x.mean()/y.mean()-1.,
                temporal=rel(x,y),mean_profile=rel(u,v),point=rel(a,b),
                cc=np.corrcoef(x,y)[0,1],outer=v[-1]/y.mean(),two=v[-2:].sum()/y.mean())


def fit(tables,n):
    ref=tables[:,2].sum(axis=-1)
    train=WINDOWS["early"]
    for k,y in methods(tables,n).items():
        x=y.sum(axis=-1)
        scale=ref[train].sum()/x[train].sum()
        for label,r in WINDOWS.items():
            for name,z in (("raw",x),("equalized",scale*x)):
                yield dict(n=n,window=label,method=k,version=name,
                           factor=1. if name=="raw" else scale,**compare(z[r],ref[r]))


def main(cache,out):
    rows=[]
    for n in (32,64,128):
        tables=np.load(cache/f"rates-{n}.npy",mmap_mode="r")
        rows.extend(fit(tables,n))
    save(out,rows)
    for r in rows:
        if r["window"]=="all" and r["method"]=="edge" and r["version"]=="raw":
            print(r)
        if r["n"]==64 and r["window"]=="late" and r["version"]=="equalized":
            print(r["method"],*(round(r[k],4) for k in ("factor","cc","temporal","mean_profile")))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("cache",type=Path)
    p.add_argument("out",type=Path)
    main(**vars(p.parse_args()))
