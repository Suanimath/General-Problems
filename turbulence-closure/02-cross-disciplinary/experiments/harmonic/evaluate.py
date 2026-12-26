"""Pair the 20 fixed origins and audit speed, equivalence and forecast quality."""
import argparse
from pathlib import Path
from trial import (MAIN,COST,BUDGETS,Grid,derive,jobs,array_hash,sha,load,save_rows)
from engine import ROLLOUT,discrepancy
from score_archive import METRICS,read,differences,subset
from holdout import average_error,score
import numpy as np


def check(frame,out,cache,hold,refdir,counts):
    source=hold/f"frame_{frame:02d}"
    manifest=load(source/"complete.json")
    for f,expected in manifest["files"].items():
        if sha(source/f)!=expected:
            raise ValueError(f)
    start=load(source/"input.json")
    dns=load(source/"dns.json")
    if dns["status"]!="complete" or dns["id"]!=manifest["id"] or start["id"]!=dns["id"]:
        raise ValueError("incorrect reference")
    ref=np.load(refdir/(dns["id"]+".npy"),allow_pickle=False)
    if len(ref)!=6 or array_hash(ref)!=dns["field_stack_id"]:
        raise ValueError("incorrect reference fields")
    times=read(out/f"time{frame:02d}.csv")
    records=[]
    g=Grid(128)
    with np.load(cache/f"frame{frame:02d}.npz",allow_pickle=False) as archive:
        for slot,(r,expected) in enumerate(zip(times,jobs(frame,counts),strict=True)):
            m,k,labels=expected
            if (int(r["frame"])!=frame or int(r["slot"])!=slot or
                (r["method"],int(r["steps"]),r["labels"])!=expected or
                r["key"]!=f"{m}_{k}" or float(r["dt"])!=.25/k or
                float(r["fft_units"])!=COST[m]*k):
                raise ValueError("schedule changed")
            if r["start"]!=start["w0_id"] or r["raw_sha256"]!=start["info"]["raw_sha256"]:
                raise ValueError("inconsistent start")
            metrics=dict.fromkeys(METRICS)
            shell=diff=spin=None
            if not int(r["failed_step"]):
                x=archive[r["key"]]
                if (not np.array_equal(x[0],ref[0]) or array_hash(x)!=r["fields"]
                        or x.shape!=ref.shape or not np.isfinite(x).all()):
                    raise ValueError("corrupted prediction")
                metrics.update(average_error(g,x,ref))
                last=score(g,x[-1],ref[-1])
                metrics.update({key:last[key] for key in METRICS[2:]})
                if k==500:
                    old=load(source/(m.replace("cart","ngm")+"_main.json"))
                    shell,diff=differences(g,x,old,metrics)
                    if m in ("ngm4","ngm6"):
                        pair=f"cart{m[-1]}_500"
                        if pair in archive:
                            spin=max(discrepancy(g,a,b) for a,b in zip(x,archive[pair],strict=True))
                            if not spin<1.e-8:
                                raise ArithmeticError("spin mismatch")
            records.append(dict(**r,**metrics,shell_diff=shell,score_diff=diff,spin_diff=spin))
    return records


def col(rows,k):
    return np.asarray([float(r[k]) for r in rows])


def metrics(records):
    for b in BUDGETS:
        ref=subset(records,b,"ngm6")
        for m in COST if b=="main" else MAIN:
            rows=subset(records,b,m)
            failures=int(np.sum(col(rows,"failed_step")>0))
            ok=failures==0 and not any(col(ref,"failed_step"))
            out=dict(budget=b,model=m,steps=rows[0]["steps"],units=rows[0]["fft_units"],
                     cases=len(rows),failures=failures)
            for label in ("cpu","wall"):
                duration=col(rows,label+"_ms")
                ratios=duration/col(ref,label+"_ms")
                out.update({label+"_ms":np.median(duration),label+"_vs6":np.median(ratios) if ok else None,
                            label+"_q10":np.quantile(ratios,.1) if ok else None,
                            label+"_q90":np.quantile(ratios,.9) if ok else None,
                            label+"_faster":int((ratios<1).sum()) if ok else None})
            for metric in METRICS:
                out[metric]=col(rows,metric).mean() if ok else None
            yield out


def gains(records):
    for b in BUDGETS:
        x=subset(records,b,"band")
        for m in ("ngm4","ngm6","visible"):
            y=subset(records,b,m)
            if any(col(x+y,"failed_step")):
                continue
            for k in METRICS[:-1]:
                a=col(x,k)
                d=col(y,k)
                yield dict(budget=b,baseline=m,metric=k,band=a.mean(),other=d.mean(),
                           reduction_pct=100*(d-a).mean()/d.mean(),wins=int((a<d).sum()),
                           ties=int((a==d).sum()),min_gap=(d-a).min(),worst_frame=int(np.argmin(d-a)))


def acceleration(records):
    for i in (4,6):
        old=subset(records,"main",f"cart{i}")
        new=subset(records,"main",f"ngm{i}")
        if any(col(old+new,"failed_step")):
            continue
        for kind in ("cpu","wall"):
            r=col(new,kind+"_ms")/col(old,kind+"_ms")
            yield dict(model=f"NGM{i}",metric=kind,ratio=np.median(r),
                       q10=np.quantile(r,.1),q90=np.quantile(r,.9),
                       reduction_pct=100*(1-np.median(r)),faster=int(np.sum(r<1)),
                       max_field_discrepancy=max(col(new,"spin_diff")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--cache",type=Path)
    p.add_argument("--holdout",type=Path,default=ROLLOUT/"holdout")
    p.add_argument("--reference",type=Path,default=ROLLOUT/"tmp"/"holdout")
    args=p.parse_args()
    plan=load(args.out/"schedule.json")["counts"]
    if derive(read(args.out/"calibration.csv"))!=plan:
        raise ArithmeticError("schedule and calibration disagree")
    if args.cache:
        rows=[]
        for frame in range(20):
            rows+=check(frame,args.out,args.cache,args.holdout,args.reference,plan)
        save_rows(args.out/"evaluated.csv",rows)
    records=read(args.out/"evaluated.csv")
    save_rows(args.out/"summary.csv",list(metrics(records)))
    save_rows(args.out/"gains.csv",list(gains(records)))
    save_rows(args.out/"acceleration.csv",list(acceleration(records)))
