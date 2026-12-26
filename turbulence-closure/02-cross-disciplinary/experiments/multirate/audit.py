"""Recompute signed differences, cross-check 500 step references and costs."""
import argparse
from pathlib import Path
import numpy as np
from sampler import (TASKS,schedule,updates,cost,STEPS,DT,Grid,ROLLOUT,HERE,
                     load,sha,array_hash,save_rows,discrepancy)
from score_archive import METRICS,read,differences
from holdout import score,average_error


def verify_order(j,rows):
    for slot,(r,(m,rule)) in enumerate(zip(rows,schedule(j),strict=True)):
        if ((int(r["frame"]),int(r["slot"]),r["method"],r["rule"])!=(j,slot,m,rule)
                or r["key"]!=f"{m}_{rule}" or int(r["steps"])!=STEPS or float(r["dt"])!=DT
                or abs(float(r["fft_units"])-cost(m,rule))>1.e-8):
            raise ValueError("schedule changed")
        n=int(r["failed_step"]) or STEPS
        if not (0<n<=STEPS and int(r["refresh"])==updates(rule,n)
                and 0<=int(r["extra_guards"])<=n-int(r["refresh"])):
            raise ValueError("bad diagnostics")


def collect(j,out,cache,hold,refdir,syms):
    root=hold/f"frame_{j:02d}"
    meta=load(root/"complete.json")
    for f,digest in meta["files"].items():
        if sha(root/f)!=digest:
            raise ValueError(f)
    first=load(root/"input.json")
    dns=load(root/"dns.json")
    if not (dns["status"]=="complete" and first["id"]==dns["id"]==meta["id"]):
        raise ValueError("missing reference")
    ref=np.load(refdir/(dns["id"]+".npy"),allow_pickle=False)
    if array_hash(ref)!=dns["field_stack_id"] or len(ref)!=6:
        raise ValueError("corrupt reference")
    rows=read(out/f"time{j:02d}.csv")
    verify_order(j,rows)
    sym=next(r for r in read(syms/f"online{j:02d}.csv") if r["method"]=="aligned")
    grid=Grid(128)
    with np.load(cache/f"frame{j:02d}.npz",allow_pickle=False) as z:
        for r in rows:
            if not (r["start"]==first["w0_id"]==sym["start"] and
                    r["raw_sha256"]==first["info"]["raw_sha256"]):
                raise ValueError("inconsistent input")
            m,rule=r["method"],r["rule"]
            stats=dict.fromkeys(METRICS)
            shell=delta=vs_full=None
            if not int(r["failed_step"]):
                a=z[r["key"]]
                if a.shape!=ref.shape or not np.array_equal(a[0],ref[0]) or array_hash(a)!=r["fields"]:
                    raise ValueError("field mismatch")
                stats.update(average_error(grid,a,ref))
                end=score(grid,a[-1],ref[-1])
                stats.update({k:end[k] for k in METRICS[2:]})
                if not np.isfinite(list(stats.values())).all():
                    raise ValueError("bad score")
                if rule=="every":
                    if m!="aligned":
                        shell,delta=differences(grid,a,load(root/(m+"_main.json")),stats)
                    elif sym["status"]=="complete":
                        delta=max(abs(float(sym[k])-stats[k]) for k in METRICS)
                        if not delta<1.e-8:
                            raise ArithmeticError("alignment disagrees with original")
                elif m+"_every" in z:
                    vs_full=discrepancy(grid,a[-1],z[m+"_every"][-1])
            yield dict(**r,**stats,max_shell_diff=shell,max_score_diff=delta,end_vs_every=vs_full)


def values(rows,k):
    return np.array([float(r[k]) for r in rows])


def ordered(records,method,rule):
    rows=[r for r in records if (r["method"],r["rule"])==(method,rule)]
    if [int(r["frame"]) for r in rows]!=list(range(20)):
        raise ValueError("expected 20 origins")
    return rows


def result(rows,other):
    failed=int((values(rows,"failed_step")!=0).sum())
    ok=not failed and not np.any(values(other,"failed_step"))
    m,rule=rows[0]["method"],rows[0]["rule"]
    out=dict(method=m,rule=rule,frames=len(rows),failures=failed,
             updates=rows[0]["refresh"],units=cost(m,rule),
             reprojections=values(rows,"extra_guards").sum() if ok else None)
    for kind in ("cpu","wall"):
        duration=values(rows,kind+"_ms")
        r=duration/values(other,kind+"_ms")
        out.update({kind+"_ms":np.median(duration),kind+"_vs6":np.median(r) if ok else None,
                    kind+"_q10":np.quantile(r,.1) if ok else None,
                    kind+"_q90":np.quantile(r,.9) if ok else None,
                    kind+"_faster":int((r<1).sum()) if ok else None})
    for k in METRICS:
        out[k]=values(rows,k).mean() if ok else None
    out["mean_change"]=values(rows,"end_vs_every").mean() if ok and all(
        r["end_vs_every"] not in (None,"") for r in rows) else None
    return out


def comparisons(records):
    a=ordered(records,"aligned","linear")
    for m,r in TASKS:
        b=ordered(records,m,r)
        if np.any(values(a+b,"failed_step")):
            continue
        cpu=values(a,"cpu_ms")/values(b,"cpu_ms")
        for k in METRICS[:-1]:
            x,y=values(a,k),values(b,k)
            diff=y-x
            rng=np.random.default_rng(251226)
            # Equal-weight circular blocks of 4 starts from the same file.
            starts=rng.integers(0,20,(50000,5,1))
            ix=(starts+np.arange(4))%20
            pooled=diff[ix].mean((1,2))
            yield dict(method=m,rule=r,metric=k,aligned_linear=x.mean(),other=y.mean(),
                       reduction_pct=100*diff.mean()/y.mean(),wins=int((diff>0).sum()),
                       ties=int((diff==0).sum()),min_diff=diff.min(),
                       low=np.quantile(pooled,.025),high=np.quantile(pooled,.975),
                       cpu_ratio=np.median(cpu),faster=int((cpu<1).sum()))


def recheck(out,records):
    if len(records)!=20*len(TASKS):
        raise ValueError("incomplete analysis")
    for j in range(20):
        rows=[r for r in records if int(r["frame"])==j]
        verify_order(j,rows)
        for r,orig in zip(rows,read(out/f"time{j:02d}.csv"),strict=True):
            if any(r[k]!=v for k,v in orig.items()):
                raise ValueError("timing differs")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--cache",type=Path)
    p.add_argument("--holdout",type=Path,default=ROLLOUT/"holdout")
    p.add_argument("--reference",type=Path,default=ROLLOUT/"tmp"/"holdout")
    p.add_argument("--symmetry",type=Path,default=HERE.parent/"symmetry"/"data")
    a=p.parse_args()
    if a.cache:
        rows=[r for j in range(20) for r in collect(j,a.out,a.cache,a.holdout,a.reference,a.symmetry)]
        save_rows(a.out/"evaluated.csv",rows)
    records=read(a.out/"evaluated.csv")
    recheck(a.out,records)
    other=ordered(records,"ngm6","every")
    targets=[result(ordered(records,m,r),other) for m,r in TASKS]
    save_rows(a.out/"summary.csv",targets)
    save_rows(a.out/"comparisons.csv",list(comparisons(records)))
    first=next(r for r in targets if (r["method"],r["rule"])==("aligned","linear"))
    print(first)
    print("All criteria:",not first["failures"] and not targets[1]["failures"] and
          first["cpu_vs6"]<=1 and first["units"]<=9500 and first["mean_E"]<targets[1]["mean_E"])
