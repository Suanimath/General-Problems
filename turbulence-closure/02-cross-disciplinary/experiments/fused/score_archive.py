"""Evaluate the native solver trajectories, independently of timing."""
import argparse
import csv
from pathlib import Path
from engine import Grid,LES,ROLLOUT
from benchmark import METHODS,schedule
import numpy as np
from run import shells,save_rows
from holdout import load,array_hash,sha,score,average_error

SPLITS=("main","work","cpu","matched_dt")
METRICS=("mean_E","mean_Z","velocity","vorticity","cc")


def read(path):
    with path.open() as src:
        return list(csv.DictReader(src))


def verify_calibration(out):
    settings=load(out/"settings.json")
    times=read(out/"calibration.csv")
    if len(times)!=12*len(METHODS):
        raise ValueError("missing calibration data")
    def cpu(m):
        rows=[r for r in times if r["method"]==m]
        if [int(r["block"]) for r in rows]!=list(range(12)):
            raise ValueError("incorrect calibration order")
        return np.array([float(r["cpu_ms"]) for r in rows])
    for method in METHODS:
        ratio=np.median(cpu(method)/cpu("ngm6"))
        steps=500 if method=="ngm6" else max(100,min(2000,5*int(90./ratio)))
        rec=settings["schedule"][method]
        if abs(rec["ratio"]-ratio)>1.e-13 or steps!=rec["cpu"]:
            raise ValueError("CPU schedule does not match stored timings")
    return settings["schedule"]


def differences(g,x,old,expected):
    def pair(u,v):
        return np.linalg.norm(u-v)/np.linalg.norm(v)
    if len(old["trace"])!=len(x):
        raise ValueError("time history mismatch")
    dif=[]
    for j,(w,t) in enumerate(zip(x,old["trace"],strict=True)):
        if abs(t["t"]-.05*j)>1.e-13:
            raise ValueError("unaligned times")
        for modes,tag in zip(shells(g,w),"EZ",strict=True):
            truth=np.asarray([t["shell"][tag+str(k)] for k in range(len(modes))])
            dif.append(pair(modes,truth))
    scores=[abs(float(old["trace"][-1]["error"][k])-expected[k]) for k in METRICS[2:]]
    scores+=[abs(float(old[k])-expected[k]) for k in METRICS[:2]]
    if max(dif+scores)>1.e-8:
        raise ArithmeticError(("primary disagreement",max(dif),max(scores)))
    return max(dif),max(scores)


def compare(frame,out,cache,holdout,reference,table):
    folder=holdout/f"frame_{frame:02d}"
    plan=load(folder/"complete.json")
    meta=load(folder/"dns.json")
    initial=load(folder/"input.json")
    for name,digest in plan["files"].items():
        if sha(folder/name)!=digest:
            raise ValueError("archive changed")
    if initial["id"]!=plan["id"] or meta["id"]!=plan["id"] or meta["status"]!="complete":
        raise ValueError("wrong reference")
    ref=np.load(reference/(meta["id"]+".npy"),allow_pickle=False)
    if array_hash(ref)!=meta["field_stack_id"] or len(ref)!=6:
        raise ValueError("corrupted reference cache")
    times=read(out/f"time{frame:02d}.csv")
    g=Grid(LES)
    with np.load(cache/f"frame{frame:02d}.npz",allow_pickle=False) as predictions:
        for j,(r,task) in enumerate(zip(times,schedule(frame,table),strict=True)):
            m,k,labels=task
            if ((int(r["frame"]),int(r["slot"]),r["method"],int(r["steps"]),r["labels"])!=
                    (frame,j,m,k,labels) or float(r["dt"])!=.25/k):
                raise ValueError("wrong schedule")
            if r["raw_sha256"]!=initial["info"]["raw_sha256"] or r["start"]!=array_hash(ref[0]):
                raise ValueError("different initial state")
            result=dict.fromkeys(METRICS)
            shell,metric=None,None
            if int(r["failed_step"])==0:
                fields=predictions[r["key"]]
                if (array_hash(fields)!=r["fields"] or fields.shape!=ref.shape or
                        not np.array_equal(fields[0],ref[0])):
                    raise ValueError("state digest or shape mismatch")
                final=score(g,fields[-1],ref[-1])
                result.update(average_error(g,fields,ref))
                result.update({k:final[k] for k in METRICS[2:]})
                if not np.isfinite(list(result.values())).all():
                    raise ValueError("invalid metric")
                if k==500:
                    old=load(folder/f"{m}_main.json")
                    shell,metric=differences(g,fields,old,result)
            yield dict(**r,**result,shell_discrepancy=shell,metric_discrepancy=metric)


def subset(records,budget,method):
    rows=[r for r in records if r["method"]==method and budget in r["labels"].split("+")]
    ids=[0,9,19] if budget=="matched_dt" else list(range(20))
    if [int(r["frame"]) for r in rows]!=ids:
        raise ValueError("missing or duplicated trajectory")
    return rows


def summarize(records):
    def values(a,key):
        return np.array([float(r[key]) for r in a])
    out=[]
    for budget in SPLITS:
        ref=subset(records,budget,"ngm6")
        for name in METHODS:
            rows=subset(records,budget,name)
            failed=[k for k,v in enumerate(rows) if int(v["failed_step"])]
            summary=dict(budget=budget,method=name,frames=len(rows),failures=len(failed),
                         steps=rows[0]["steps"],fft_units=rows[0]["fft_units"])
            ok=not failed and not any(int(r["failed_step"]) for r in ref)
            for label in ("cpu","wall"):
                key=label+"_ms"
                t=values(rows,key)
                ratio=t/values(ref,key)
                summary.update({key:np.median(t),label+"_ratio":np.median(ratio) if ok else None,
                                label+"_p10":np.quantile(ratio,.1) if ok else None,
                                label+"_p90":np.quantile(ratio,.9) if ok else None,
                                label+"_faster":int(np.sum(ratio<1)) if ok else None})
            for key in METRICS:
                summary[key]=None if not ok else values(rows,key).mean()
            out.append(summary)
    return out


def pairs(records):
    for budget in SPLITS:
        a=subset(records,budget,"band")
        for name in ("ngm6","ngm4","visible"):
            b=subset(records,budget,name)
            if any(int(r["failed_step"]) for r in a+b):
                continue
            for key in METRICS[:-1]:
                x=np.array([float(r[key]) for r in a])
                y=np.array([float(r[key]) for r in b])
                gap=y-x
                yield dict(budget=budget,baseline=name,key=key,frames=len(gap),
                           band=x.mean(),other=y.mean(),reduction_pct=100*gap.mean()/y.mean(),
                           wins=int(np.sum(gap>0)),ties=int(np.sum(gap==0)),min_gap=gap.min(),
                           worst_id=a[int(np.argmin(gap))]["frame"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--cache",type=Path,help="Omit to summarize existing evaluated rows without rerunning")
    p.add_argument("--holdout",type=Path,default=ROLLOUT/"holdout")
    p.add_argument("--reference",type=Path,default=ROLLOUT/"tmp"/"holdout")
    opt=p.parse_args()
    table=verify_calibration(opt.out)
    if opt.cache:
        recs=[]
        for i in range(20):
            recs.extend(compare(i,opt.out,opt.cache,opt.holdout,opt.reference,table))
        save_rows(opt.out/"evaluated.csv",recs)
    recs=read(opt.out/"evaluated.csv")
    save_rows(opt.out/"summary.csv",summarize(recs))
    save_rows(opt.out/"paired.csv",list(pairs(recs)))
