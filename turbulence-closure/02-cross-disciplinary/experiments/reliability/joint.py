"""Unconditional acceptance curves in real KF256 deployments, no failure penalty."""
from argparse import ArgumentParser
import csv
from functools import lru_cache
import json
import math
from pathlib import Path
import sys
import numpy as np
from scipy.stats import binomtest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"kf256"))
from run_kf import save,read
from paired import weights

PROGRAMS={"climate":("steady64","steady32","wide64","wide32","stress64","stress32","margin64"),
          "sweep":("pressure","late"),"transport":("extended","whole")}
BILL=("wall_s","device_s","fft_units")
CUTS=(.10,.15,.20)


def data(p):
    cost={r["tag"]:np.array([float(r[k]) for k in BILL]) for r in read(p/"cost.csv")}
    rec=read(p/"scores.csv")
    if not all(np.isfinite(v).all() and min(v)>0 for v in cost.values()):
        raise ValueError("missing resource")
    values={}
    for name in ("public",*cost):
        rows=[r for r in rec if r["tag"]==name]
        idx=[int(r["trajectory"]) for r in rows]
        if name=="public":
            ids=idx
            if len(set(ids))!=len(ids) or len(ids) not in (30,39):
                raise ValueError("trajectory count")
        if idx!=ids or any(r["success"] not in ("True","False") or
                             (r["success"]=="True")!=bool(r["log_E"]) for r in rows):
            raise ValueError("trajectory mask")
        success=np.array([r["success"]=="True" for r in rows])
        v=np.array([float(r["log_E"]) if r["log_E"] else np.inf for r in rows])
        if min(v)<0 or not np.array_equal(success,np.isfinite(v)):
            raise ValueError("invalid metric")
        if name!="public":
            values[name]=v
    return values,cost


def curve(a,b):
    if (a.shape!=b.shape or a.ndim!=1 or len(a)<1 or np.isnan(a).any() or np.isnan(b).any()
          or np.min(a)<0. or np.min(b)<0.):
        raise ValueError("expected nonnegative or infinite scores")
    support=np.unique(np.r_[0.,a[np.isfinite(a)],b[np.isfinite(b)]])
    # Right continuity counts all ties at once. Infinities never meet a finite threshold.
    x,y=(np.searchsorted(np.sort(v),support,side="right") for v in (a,b))
    diff=x-y
    dkw=np.sqrt(2.*np.log(4./.05)/len(a))
    peak=int(np.argmax(diff))
    low=int(np.argmin(diff))
    return dict(total=len(a),left=int(x[-1]),right=int(y[-1]),
        paired_better=int((a<b).sum()),paired_worse=int((a>b).sum()),
        paired_tied=int((a==b).sum()),worst_difference=int(diff[low]),
        worst_at=float(support[low]),best_difference=int(diff[peak]),
        best_at=float(support[peak]),dkw=dkw,max_lower=diff[peak]/len(a)-dkw,
        weak=bool(not np.any(diff<0)),strict_some=bool((diff>=0).all() and (diff>0).any()))


@lru_cache(None)
def pval(u,v):
    return binomtest(u,u+v).pvalue if u+v else 1.


def at(a,b,r):
    x=a<=r
    y=b<=r
    u,v=map(int,((x&~y).sum(),(y&~x).sum()))
    d=x.astype(float)-y
    q=weights(len(d))@d
    lo,hi=np.quantile(q,[.025,.975])
    return dict(tolerance=r,passed=int(x.sum()),base_passed=int(y.sum()),only=u,base_only=v,
                gain=(u-v)/len(d),low=lo,high=hi,p=pval(u,v))


def examine(kind,key):
    p=HERE.parent/kind/"results"/key
    vs,bill=data(p)
    if kind=="climate":
        names=(["wave"] if key.startswith(("stress","margin")) else ["fast","quick","strong_tail"])
    else:
        names=json.loads((HERE.parent/kind/"locked"/(key+".json")).read_text())["detail"]
    pairs=[]; grid=[]; front=[]
    for name in names:
        a=vs[name]
        eligible=[m for m,x in bill.items() if m!=name and np.all(x<=bill[name])]
        for m,b in vs.items():
            if m==name:
                continue
            hdr=dict(program=kind,group=key,tag=name,base=m,
                  within=bool(np.all(bill[name]<=bill[m])),
                  base_fits=bool(m in eligible))
            pairs.append(dict(**hdr,**curve(a,b)))
            grid.extend(dict(**hdr,**at(a,b,r)) for r in CUTS)
        for r in CUTS:
            scores=sorted(((int((vs[m]<=r).sum()),m) for m in eligible),reverse=True)
            best=scores[0][0] if scores else None
            front.append(dict(program=kind,group=key,tag=name,tolerance=r,passed=int((a<=r).sum()),
                      total=len(a),rivals=len(eligible),best=best,
                      names=" ".join(sorted(m for k,m in scores if k==best))))
    return pairs,grid,front


def main(out,programs):
    for kind in programs:
        results=[examine(kind,k) for k in PROGRAMS[kind]]
        dest=out/kind
        dest.mkdir(exist_ok=True,parents=True)
        for i,f in enumerate(("dominance","acceptance","frontier")):
            save(dest/(f+".csv"),[v for t in results for v in t[i]])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--programs",choices=PROGRAMS,nargs="+",default=list(PROGRAMS))
    main(**vars(p.parse_args()))
