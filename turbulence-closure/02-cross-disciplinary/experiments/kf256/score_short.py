"""Verify forecast hashes, then access the withheld future fields and score."""
import argparse
import json
import numpy as np
from pathlib import Path
from run_kf import (open_record,read,save,lowpass,digest,array_id,ORIGINS,GRIDS,
                    COUNT,REFINE,STEPS,H,cost)
from short_protocol import BLOCKS,schedule,sequence,key
from metrics import compare,window,ERRORS
from paired import paired


def check(out):
    files=json.loads((out/"predictions.json").read_text())
    expected={"run.json","short_setup.csv","short_tracks.csv","short_times.csv"}
    if set(files)!=expected or any(digest(out/f)!=files[f] for f in files):
        raise ValueError("modified timing or prediction metadata")
    source=json.loads((out/"run.json").read_text())["source"]
    if len(source)!=64:
        raise ValueError("missing source")
    return source


def verify_timing(out):
    data=read(out/"short_times.csv")
    planned=0
    result=[]
    for n,k in BLOCKS:
        methods,idx,f=schedule(n,k)
        for j,t in enumerate(ORIGINS):
            for h in range(f):
                for pos,m in enumerate(sequence(n,k,j,h)):
                    r=data[planned]
                    planned+=1
                    mult={"fast":29*cost("band",n)/11,"line":29.,"balance":25.,"jh":25.}
                    one=mult[m] if m in mult else 5*cost(m,n)
                    if ((n,k,t,h+1,pos,len(idx))!=tuple(int(r[q]) for q in
                         ("n","steps","origin","t","slot","batch")) or r["model"]!=m
                         or float(r["dt"])!=H/k or abs(float(r["fft_units"])-one*k*len(idx))>1.e-7
                         or min(float(r[p]) for p in ("device_s","wall_s"))<=0):
                        raise ValueError("wrong schedule or time")
        def subset(method,metric):
            return np.array([float(r[metric]) for r in data if int(r["n"])==n and
                            int(r["steps"])==k and r["model"]==method])
        for m in methods:
            row=dict(n=n,steps=k,model=m,batch=len(idx),blocks=2*f)
            for p in ("fft_units","device_s","wall_s"):
                a=subset(m,p)
                b=subset("ngm6",p)
                row.update({p:a.sum(),p+"_median_ratio":np.median(a/b),
                            p+"_ratio":a.sum()/b.sum()})
            result.append(row)
    if planned!=len(data):
        raise ValueError("unexpected timing")
    return result


def evaluate(root,out,cache):
    sha=check(out)
    x,ident=open_record(root)
    if sha!=ident:
        raise ValueError("different source")
    tracks=read(out/"short_tracks.csv")
    offset=0
    rows=[]
    refine=[]
    for n,k in BLOCKS:
        methods,ids,nf=schedule(n,k)
        for t in ORIGINS:
            truth=np.array([[lowpass(x[i,h],n) for h in range(t,t+nf+1)] for i in ids])
            for m in methods:
                a=np.load(cache/(key(n,k,t,m)+".npy"),allow_pickle=False)
                if a.shape!=truth.shape or a.dtype!=np.complex128:
                    raise ValueError("wrong forecast layout")
                if k==2*STEPS:
                    main=np.load(cache/(key(n,STEPS,t,m)+".npy"),allow_pickle=False,mmap_mode="r")
                for pos,i in enumerate(ids):
                    r=tracks[offset]
                    offset+=1
                    if ((n,k,t,i,nf)!=tuple(int(r[q]) for q in
                        ("n","steps","origin","trajectory","frames"))
                        or m!=r["model"] or array_id(x[i,t])!=r["raw"]
                        or array_id(truth[pos,0])!=r["input"] or array_id(a[pos])!=r["pred"]
                        or not np.array_equal(a[pos,0],truth[pos,0])):
                        raise ValueError("unmatched trajectory or input")
                    fail=int(r["failed_step"])
                    if int(r["steps_done"])!=(fail or k*nf):
                        raise ValueError("bad completion count")
                    for h in range(1,nf+1):
                        item=dict(n=n,steps=k,origin=t,trajectory=i,model=m,h=h,failed_step=fail,
                                  **dict.fromkeys((*ERRORS,"mean_E","mean_Z")))
                        if not fail or h*k<fail:
                            item.update(compare(a[pos,h],truth[pos,h]))
                            if h==nf:
                                item.update(window(a[pos],truth[pos]))
                        rows.append(item)
                    if k==2*STEPS:
                        base=next(d for d in rows if d["steps"]==STEPS and d["n"]==n and
                                  d["origin"]==t and d["trajectory"]==i and d["model"]==m
                                  and d["h"]==1)
                        valid=not (fail or base["failed_step"])
                        refine.append(dict(origin=t,trajectory=i,model=m,complete=valid,
                             difference=compare(main[i,1],a[pos,1])["vorticity"] if valid else None,
                             coarse=base["vorticity"],fine=item["vorticity"]))
    if offset!=len(tracks):
        raise ValueError("unmatched prediction count")
    save(out/"horizons.csv",rows)
    save(out/"refinement.csv",refine)


def vector(rows,key,ids):
    if len(rows)!=2*len(ids) or not all(r[key] for r in rows):
        raise ValueError("missing score")
    z={(int(r["origin"]),int(r["trajectory"])):float(r[key]) for r in rows}
    a=np.array([[z[t,i] for t in ORIGINS] for i in ids])
    return a.mean(axis=1),a.mean(axis=0)


def summarize(out):
    check(out)
    data=read(out/"horizons.csv")
    tim=verify_timing(out)
    summary=[]
    pairs=[]
    for n,k in BLOCKS:
        methods,ids,nf=schedule(n,k)
        chosen=[r for r in data if int(r["n"])==n and int(r["steps"])==k]
        if len(chosen)!=2*nf*len(methods)*len(ids):
            raise ValueError("wrong sample count")
        for m in methods:
            runs=[r for r in chosen if r["model"]==m and int(r["h"])==nf]
            fail=sum(int(r["failed_step"])>0 for r in runs)
            row=next(t for t in tim if t["n"]==n and t["steps"]==k and t["model"]==m)
            row.update(starts=2*len(ids),failures=fail,
                       under_ngm6=not fail and all(row[p+"_ratio"]<=1. for p in
                                      ("fft_units","device_s","wall_s")))
        for h in range(1,nf+1):
            sample=[r for r in chosen if int(r["h"])==h]
            metrics=ERRORS+(("mean_E","mean_Z") if h==nf else ())
            for metric in metrics:
                a={}
                for m in methods:
                    runs=[r for r in sample if r["model"]==m]
                    fail=sum(int(r["failed_step"])>0 for r in runs)
                    info=dict(n=n,steps=k,model=m,h=h,metric=metric,failures=fail,
                              mean=None,t0=None,t250=None)
                    if not fail:
                        v,by_start=vector(runs,metric,ids)
                        a[m]=v
                        info.update(mean=v.mean(),t0=by_start[0],t250=by_start[1])
                    summary.append(info)
                for model in ("band","fast","line"):
                    if model not in a:
                        continue
                    for b in a:
                        if model!=b:
                            pairs.append(dict(n=n,steps=k,h=h,model=model,base=b,metric=metric,
                                         **paired(a[model],a[b],metric=="cc")))
    save(out/"short_summary.csv",summary)
    save(out/"short_pairs.csv",pairs)
    save(out/"short_budget.csv",tim)
    for r in pairs:
        if (r["model"]=="band" and r["base"]=="ngm6" and r["metric"]=="vorticity"
                and r["steps"]==STEPS and r["h"]==1):
            print(r,flush=True)


def a_priori(out):
    from single import OFFLINE
    check(out)
    frames=read(out/"single.csv")
    start={(r["n"],r["trajectory"],r["origin"]):r["raw"] for r in read(out/"short_tracks.csv")}
    by_model=[]
    pairs=[]
    if any(start[r["n"],r["trajectory"],r["origin"]]!=r["raw"] for r in frames):
        raise ValueError("unmatched single frame")
    for n in GRIDS:
        chosen=[r for r in frames if int(r["n"])==n]
        if len(chosen)!=len(OFFLINE)*2*COUNT:
            raise ValueError("incomplete offline evaluation")
        fields=("pt_cc","pt_rel","pz_cc","pz_rel","t12_cc","t12_rel","res_cc","res_rel","sign")
        by={}
        for m in OFFLINE:
            part=[r for r in chosen if r["model"]==m]
            by[m]={k:vector(part,k,range(COUNT))[0] for k in fields if m!="LL" or k!="res_cc"}
            row=dict(n=n,model=m,**{k:by[m][k].mean() if k in by[m] else None for k in fields})
            for k in ("pt","pz"):
                p=sum(float(r[k+"_mean"]) for r in part)
                q=sum(float(r[k+"_true"]) for r in part)
                row.update({k+"_mean":p/len(part),k+"_truth":q/len(part),k+"_ratio":p/q})
            by_model.append(row)
        for m in OFFLINE:
            if m=="band":
                continue
            for k in fields:
                if k in by[m]:
                    pairs.append(dict(n=n,model="band",baseline=m,metric=k,**paired(
                        by["band"][k],by[m][k],k.endswith("cc") or k=="sign")))
    save(out/"single_summary.csv",by_model)
    save(out/"single_pairs.csv",pairs)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--root",type=Path)
    p.add_argument("--cache",type=Path)
    opt=p.parse_args()
    if opt.root or opt.cache:
        if not (opt.root and opt.cache):
            p.error("root and cache required together")
        evaluate(opt.root,opt.out,opt.cache)
    summarize(opt.out)
    if (opt.out/"single.csv").exists():
        a_priori(opt.out)
