"""Constrained drift on square layers of the visible band. No online learning."""
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"edge"))
from transfer import save
from run_kf import read

SOURCES=("case1","kf")
SIZES=(32,64,128)
TAPS=("flux","joint")
MIN_BACK=-.05
MIN_GAIN=.5


def coefficients(s,method):
    """Project the loss and resolved drift in a real inner product.
    On zero-power or collinear directions the gain convention is one.
    """
    if method not in TAPS or np.shape(s)[0]!=9 or not np.isfinite(s).all():
        raise ValueError("fit input")
    w,_,dz,_,_,jj,jm,wj,_=s
    det=w*jj-wj*wj
    b=np.zeros_like(w,dtype=float)
    if method=="joint":
        np.divide(w*jm+wj*dz,det,out=b,where=det>1.e-11*w*jj)
        b=np.clip(b,MIN_GAIN-1.,0.)
    a=np.divide(dz+b*wj,w,out=np.zeros_like(w,dtype=float),where=w>0.)
    # All data rows use the unconstrained radial optimum. In an unseen
    # situation with extreme backscatter retain the linear stability floor.
    return 1.+b,np.maximum(a,MIN_BACK)


def check(s,g,a):
    w,_,dz,_,mm,jj,jm,wj,_=s
    b=g-1
    modeled=a*w-b*wj
    rss=mm+b**2*jj+a**2*w-2*(b*jm+a*dz+a*b*wj)
    return dict(loss=float(mm.sum()),residual=float(rss.sum()),
        explained=float(1.-rss.sum()/mm.sum()),flux=float(dz.sum()),
        estimate=float(modeled.sum()),rel_dZ=float((modeled-dz).sum()/dz.sum()),
        profile=float(np.linalg.norm(modeled-dz)/np.linalg.norm(dz)),
        inf_abs=float(np.max(abs(modeled-dz))),gain_min=float(g.min()),a_min=float(a.min()))


def moments(a):
    """Equilibrium second moments for a fixed splitting of the JH comparator."""
    W=a[:,0]
    x,y=np.indices(W.shape[1:])
    q=x*x+y*y
    k=W.shape[1]
    m=W.sum(axis=(1,2)); m1=(W*q).sum(axis=(1,2)); m2=(W*q*q).sum(axis=(1,2))
    weight=1./(k**6*(1.-.95/np.log(k)))
    lam=weight*np.sqrt(m2)
    target=a[:,2].sum(axis=(1,2))
    t=lam*(m2-.95*m1*m1/m)
    return dict(jh_lambda=float(lam.mean()),jh_gamma=float(.95*np.dot(lam,m1/m)/lam.sum()),
                jh_budget=float(t.mean()),matched_A=float(2*(target.sum()/t.sum())**(-2./3.)))


def train(a):
    length=len(a)
    s=a.sum(axis=-1)
    rows=[]; params=[]
    for portion,fit,test in (("early_to_late",s[:length//2],s[length//2:]),
                             ("late_to_early",s[length//2:],s[:length//2]),
                             ("same",s,s)):
        for method in TAPS:
            g,d=coefficients(fit.mean(axis=0),method)
            r=check(test.mean(axis=0),g,d)
            rows.append(dict(partition=portion,method=method,**r))
            if portion=="same":
                if r["inf_abs"]>5.e-12 or r["a_min"]<=MIN_BACK:
                    raise ArithmeticError("mean layer budget")
                for j in range(len(g)):
                    params.append(dict(method=method,normal=j,gain=float(g[j]),extra=float(d[j])))
    return rows,params,moments(a)


@dataclass(frozen=True)
class Params:
    gain: np.ndarray
    extra: np.ndarray
    jh_lambda: float
    jh_gamma: float
    matched_A: float


def load(source,n,method="joint",folder=HERE/"fit"):
    if source not in SOURCES or n not in SIZES or method not in TAPS:
        raise ValueError("unknown calibration")
    def select(path):
        return [r for r in read(folder/path) if r["source"]==source and int(r["n"])==n]
    a=[r for r in select("layers.csv") if r["method"]==method]
    [s]=select("splitting.csv")
    if [int(r["normal"]) for r in a]!=list(range(n//2)):
        raise ValueError("incomplete bands")
    g=np.array([float(r["gain"]) for r in a])
    d=np.array([float(r["extra"]) for r in a])
    vals=[float(s[key]) for key in ("jh_lambda","jh_gamma","matched_A")]
    if not (np.all((g>=MIN_GAIN)&(g<=1.)) and np.all(d>=MIN_BACK)
            and np.isfinite(d).all() and all(v>0. and np.isfinite(v) for v in vals)
            and g[0]==1. and d[0]==0.):
        raise ValueError("inadmissible drift")
    return Params(g,d,*vals)


def main(root,out):
    out.mkdir(exist_ok=True,parents=True)
    checks=[]; coeff=[]; split=[]
    for src,base,start,num in (("case1","transport",0,100),("kf","edge",10,500)):
        for n in SIZES:
            y=np.load(root/base/f"rates-{n}.npy",allow_pickle=False,mmap_mode="r")
            if y.shape!=(num,9,n//2,n//2) or y.dtype!=np.float64:
                raise ValueError("training summary changed")
            rows,params,sp=train(y[start:])
            checks.extend(dict(source=src,n=n,**r) for r in rows)
            coeff.extend(dict(source=src,n=n,**r) for r in params)
            split.append(dict(source=src,n=n,**sp))
    for name,records in (("check",checks),("layers",coeff),("splitting",split)):
        save(out/f"{name}.csv",records)
    for r in checks:
        if r["partition"]=="early_to_late":
            print(r["source"],r["n"],r["method"],
                "unseen fraction explained, mean layer residual, relative bias",
                *("%.5f"%r[key] for key in ("explained","profile","rel_dZ")))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    main(**vars(p.parse_args()))
