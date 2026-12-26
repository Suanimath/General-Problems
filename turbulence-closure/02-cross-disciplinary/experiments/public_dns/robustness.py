"""Post-unblinding summaries, separate from the primary protocol."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
import numpy as np
from fields import SIZES
from summarize import read,save,col,collect,align


def orientations(diag,cases,data):
    """All 16 possible global sign choices across the four cases."""
    rev={c:read(diag/f"case{c}-orientation.csv") for c in cases}
    b=align(cases,data,"point","band","pt_cc")
    r=align(cases,data,"point","band","pt_rel")
    n=align(cases,data,"point","NGM6","pt_cc")
    ll=align(cases,data,"point","LL","pt_cc")
    rev_b=np.array([col(rev[c],"reverse_cc") for c in cases])
    rev_r=np.array([col(rev[c],"reverse_rel") for c in cases])
    assert np.array_equal(n,np.array([col(rev[c],"ngm6_point_vs_point") for c in cases]))
    for flip in product((False,True),repeat=4):
        use=np.asarray(flip)[:,None]
        pred=np.where(use,rev_b,b)
        err=np.where(use,rev_r,r)
        yield dict(reversed=" ".join(str(c) for i,c in enumerate(cases) if flip[i]) or "none",
                   cc=pred.mean(),rel=err.mean(),delta_ngm6=(pred-n).mean(),
                   min_ngm6=(pred-n).min(),wins_ngm6=np.count_nonzero(pred>n),
                   delta_ll=(pred-ll).mean(),min_ll=(pred-ll).min(),wins_ll=np.count_nonzero(pred>ll))


def aggregations(cases,data):
    """Quantify the effect of changing the meaning of a four-case correlation."""
    n=np.asarray([SIZES[c] for c in cases],float)[:,None]
    for m in ["NGM4","NGM6","LL","patch","band"]:
        def vals(k):
            return align(cases,data,"point",m,k)
        cc=vals("pt_cc")
        sx,sy=vals("pt_std"),vals("ref_std")
        x,y=vals("pt_mean"),vals("pt_true")
        for key,p in [("equal",0),("grid_side",1),("grid_area",2)]:
            weight=np.broadcast_to(n**p,cc.shape)
            def avg(v):
                return np.average(v,weights=weight)
            cov=avg(cc*sx*sy)
            pool=(cov+avg((x-avg(x))*(y-avg(y))))/np.sqrt(
                (avg(sx**2)+avg((x-avg(x))**2))*(avg(sy**2)+avg((y-avg(y))**2)))
            yield dict(method=m,weights=key,mean_cc=avg(cc),pooled=pool,
                       pooled_centered=cov/np.sqrt(avg(sx**2)*avg(sy**2)))


def averaged_groups(records,by,fields):
    result=defaultdict(list)
    for r in records:
        for c in (r["case"],"macro"):
            result[(c,)+tuple(r[k] for k in by)].append(r)
    for (case,*values),rows in result.items():
        if len(rows)!=(80 if case=="macro" else 20):
            raise ValueError(f"incomplete data for {case} {values}")
        stats=dict(case=case,**dict(zip(by,values,strict=True)),frames=len(rows))
        for f in fields:
            x=col(rows,f)
            if not np.all(np.isfinite(x)):
                raise ValueError(f"nonfinite {case} {f}")
            stats.update({f:x.mean(), f+"_min":x.min(),f+"_max":x.max()})
        yield stats


def extra(diag,dest):
    hidden=[]
    rhs=[]
    for case in SIZES:
        hidden+=read(diag/f"case{case}-hidden.csv")
        rhs+=read(diag/f"case{case}-rhs.csv")
    save(dest/"recovery.csv",averaged_groups(hidden,[],list(hidden[0])[2:]))
    save(dest/"rhs.csv",averaged_groups(rhs,["model"],list(rhs[0])[3:]))
    for row in rhs:
        row["improves_ll"]=float(row["flux_vs_ll"])<1.
        row["consistent_1e6"]=float(row["consistency"])<=1.e-6
    save(dest/"rhs_rates.csv",averaged_groups(rhs,["model"],["improves_ll","consistent_1e6"]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("diag",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--skip-extra",action="store_true")
    opts=p.parse_args()
    opts.dest.mkdir(exist_ok=True,parents=True)
    cases,_,data,_=collect(opts.raw,"test")
    save(opts.dest/"direction.csv",orientations(opts.diag,cases,data))
    save(opts.dest/"weights.csv",aggregations(cases,data))
    if not opts.skip_extra:
        extra(opts.diag,opts.dest)
