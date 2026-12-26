"""Recompute paired one-output costs without any device calls."""
import csv
from argparse import ArgumentParser
from pathlib import Path
import numpy as np



def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def summarize(path):
    rows=table(path/"timings.csv")
    codes=sorted({(int(r["n"]),r["label"]) for r in rows})
    if len(codes)!=16 or len(rows)!=352:
        raise ValueError("not all trials saved")
    for n,k in codes:
        a=[r for r in rows if int(r["n"])==n and r["label"]==k]
        assert (len(a)==22 and len({r["input"] for r in a})==1
                and all(len({r["output"] for r in a if int(r["reduced"])==b})==1 for b in (0,1)))
        for j in range(11):
            p=a[2*j:2*j+2]
            if (set(int(r["reduced"]) for r in p)!={0,1} or [int(r["slot"]) for r in p]!=[0,1]
                    or any(int(r["repeat"])!=j for r in p)):
                raise ValueError("bad pair")
        b=sorted(a,key=lambda r:(int(r["repeat"]),int(r["reduced"])))
        def data(t):
            return np.array([float(row[t]) for row in b]).reshape(-1,2)
        r=dict(n=n,label=k,repeats=11,batch=a[0]["batch"],k=a[0]["k"],
               max_relative=np.max(data("relative")))
        assert r["max_relative"]<1.e-8
        index=np.random.default_rng(251226).integers(0,11,(50000,11))
        for key in ("wall_s","device_s","work"):
            x=data(key)
            if not np.all((x>0)&np.isfinite(x)):
                raise ValueError("accessing an unmeasured cost")
            u,v=x.sum(axis=0)
            r[key+"_prior"]=u
            r[key+"_accelerated"]=v
            r[key+"_ratio"]=v/u
            if key!="work":
                p,q=x[index].sum(axis=1).T
                lo,hi=np.quantile(q/p,[.025,.975])
                r[key+"_low"]=lo
                r[key+"_high"]=hi
                r[key+"_wins"]=int(np.sum(x[:,1]<x[:,0]))
        for key in ("setup_s","buffer_bytes"):
            q=data(key)
            assert np.all(q==q[0])
            r[key+"_prior"],r[key+"_accelerated"]=q[0]
        yield r


def main(folder):
    a=list(summarize(folder))
    with (folder/"paired.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(a[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(a)
    for r in a:
        print(r["n"],r["label"],"%.3f [%.3f, %.3f], %.3f, %.3f" % tuple(
              r[k] for k in ("wall_s_ratio","wall_s_low","wall_s_high","device_s_ratio","work_ratio")))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    main(**vars(p.parse_args()))
