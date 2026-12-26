"""Verify the campaign, project public future fields, then compute paired metrics."""
import argparse
from dataclasses import asdict
from pathlib import Path
import json
import numpy as np
from scipy import fft
from protocol import H,KEYS,COUNT,case,schedule,order,units,primary
from pilot import grid
from run_kf import open_record,read,save,digest,array_id,lowpass
from fields import resize
from metrics_long import (compare,SCALARS,LOSSES,signed_rates,reduce_window,
                          first_step,errors,paired,distance)


def check(out,c):
    index=json.loads((out/"complete.json").read_text())
    files=index["data"]
    if (set(files)!={"run.json","setup.csv","times.csv","tracks.csv"}
            or any(digest(out/k)!=v for k,v in files.items())):
        raise ValueError("unsealed inputs")
    meta=json.loads((out/"run.json").read_text())
    jobs=schedule(c)
    if (meta["condition"]!=asdict(c) or set(index["hashes"])!=set(jobs)
            or meta["jobs"]!=[asdict(j) for j in jobs.values()] or meta["interval"]!=H):
        raise ValueError("changed protocol")
    tracks=read(out/"tracks.csv")
    records={m:[r for r in tracks if r["tag"]==m] for m in jobs}
    if len(tracks)!=len(jobs)*COUNT:
        raise ValueError("wrong archive size")
    for m,rows in records.items():
        if [int(r["trajectory"]) for r in rows]!=list(range(COUNT)):
            raise ValueError("missing or repeated track")
        for i,r in enumerate(rows):
            fail=int(r["failed_step"])
            if (not 0<=fail<=c.horizon*jobs[m].k
                    or int(r["steps_done"])!=(fail or c.horizon*jobs[m].k)
                    or not 0.<float(r["min_factor"])<=1.
                    or (float(r["peak"])>1.e4 and not fail)
                    or any(r[q]!=records["ngm6"][i][q] for q in ("input","raw"))):
                raise ArithmeticError((m,i,"inconsistent status/input"))
    return index,meta["source"],records


def observed(x,c,records):
    # Coarsening by a fresh FFT and the physical target width at every time.
    z=np.empty((c.horizon+1,COUNT,c.n,c.n//2+1),np.complex128)
    q=grid(c.n)[2]
    g=np.exp(-q*(2*np.pi*c.cells/c.n)**2/24)
    for h in range(c.horizon+1):
        a=x[:,c.origin+h]
        w=fft.rfft2(np.ascontiguousarray(a.transpose(0,2,1),dtype=np.float64),
                    norm="forward",workers=1)
        w[:,0,0]=0
        z[h]=resize(w,c.n)*g
    for i,r in enumerate(records["ngm6"]):
        frame=x[i,c.origin]
        v=lowpass(frame,c.n)
        if c.cells!=2:
            v*=g/grid(c.n)[-1]
        if (array_id(frame)!=r["raw"] or array_id(v)!=r["input"]
                or np.linalg.norm(v-z[0,i])>1.e-14*np.linalg.norm(v)):
            raise ArithmeticError("different public start")
    return z


def convert(x,sha,out,cache,c):
    index,source,recs=check(out,c)
    if source!=sha:
        raise ValueError("different reference")
    ref=observed(x,c,recs)
    keep={}
    for m in ("public",*schedule(c)):
        if m=="public":
            w=ref
            ok=np.ones(COUNT,bool)
        else:
            file=cache/(m+".npy")
            if digest(file)!=index["hashes"][m]:
                raise ValueError("forecast archive hash")
            w=np.load(file,allow_pickle=False,mmap_mode="r")
            ok=np.array([int(r["failed_step"])==0 for r in recs[m]])
            if (w.shape!=ref.shape or w.dtype!=ref.dtype or
                    any(array_id(w[0,i])!=r["input"] for i,r in enumerate(recs[m]))):
                raise ValueError("incorrect archive layout")
            if np.any(w[-1,~ok]):
                raise ArithmeticError("failure did not latch")
        sp,st,his=reduce_window(w,c.burn,ok)
        keep[m+"_shells"]=sp
        keep[m+"_moments"]=st
        keep[m+"_history"]=his
        keep[m+"_short"]=first_step(w,ref,ok)
        print(c.name,m,"complete",int(ok.sum()),flush=True)
    np.savez_compressed(out/"statistics.npz",**keep)
    (out/"statistics.sha256").write_text(digest(out/"statistics.npz")+"  statistics.npz\n")


def timing(out,c,records):
    setup=read(out/"setup.csv")
    ts=read(out/"times.csv")
    jobs=schedule(c)
    if [e["tag"] for e in setup]!=list(jobs) or len(ts)!=len(jobs)*c.blocks:
        raise ValueError("duration or job mismatch")
    totals={}
    slot=0
    for b in range(c.blocks):
        for i,m in enumerate(order(c,b)):
            r=ts[slot]
            slot+=1
            j=jobs[m]
            if (r["tag"]!=m or int(r["block"])!=b or int(r["slot"])!=i
                    or int(r["k"])!=j.k or float(r["dt"])!=H/j.k
                    or int(r["batch"])!=COUNT or not np.isclose(float(r["fft_units"]),
                        c.block*COUNT*units(c,j),rtol=1.e-12)
                    or min(float(r[k]) for k in ("wall_s","device_s"))<=0.):
                raise ValueError("timed schedule mismatch")
            failures=sum(0<int(e["failed_step"])<=j.k*(b+1)*c.block for e in records[m])
            if int(r["failed"])!=failures:
                raise ValueError((m,b,"unstable member count mismatch"))
    def values(m,k):
        return np.array([float(r[k]) for r in ts if r["tag"]==m])
    for m,s in zip(jobs,setup,strict=True):
        q=dict(tag=m,native=int(s["native"]),steps=int(s["k"]),setup_s=float(s["setup_s"]),
               buffers_MiB=int(s["buffer_bytes"])/2**20)
        for clock in ("fft_units","device_s","wall_s"):
            a=values(m,clock)
            b=values("ngm6",clock)
            p=np.quantile(a/b,[.1,.5,.9])
            q.update({clock:a.sum(),clock+"_vs6":a.sum()/b.sum(),
                      clock+"_p10":p[0],clock+"_median":p[1],clock+"_p90":p[2]})
        q["job_s"]=q["wall_s"]+q["setup_s"]
        q["member_wall_ms_per_time"]=q["wall_s"]*1000/(COUNT*c.horizon*H)
        totals[m]=q
    return totals


def compete(a,b):
    r={k+"_ratio":a[k]/b[k] for k in ("fft_units","device_s","wall_s","job_s")}
    r["within"]=all(a[k]<=b[k] for k in ("fft_units","device_s","wall_s"))
    return r


def statistics(out,c,records):
    f=out/"statistics.npz"
    if digest(f)!=(out/"statistics.sha256").read_text().split()[0]:
        raise ValueError("changed reduction")
    with np.load(f,allow_pickle=False) as z:
        data={m:z[m] for m in z.files}
    sp={m:data[m+"_shells"] for m in ("public",*records)}
    st={m:data[m+"_moments"] for m in ("public",*records)}
    failed={m:np.array([int(r["failed_step"])>0 for r in rows]) for m,rows in records.items()}
    for m in sp:
        ok=~failed[m] if m!="public" else np.ones(COUNT,bool)
        if (not np.isfinite(sp[m][ok]).all() or not np.isfinite(st[m][ok]).all()
                or np.any(np.isfinite(sp[m][~ok])) or np.any(np.isfinite(st[m][~ok]))
                or not np.allclose(sp[m][ok].sum(axis=-1),st[m][ok,0,:2],rtol=1.e-12,atol=1.e-14)
                or not np.allclose(st[m][ok,0],.5*(st[m][ok,1]+st[m][ok,2]),rtol=1.e-12)):
            raise ArithmeticError("inconsistent spectrum or status")
    return sp,st,data,failed


def tables(out,c):
    _,_,recs=check(out,c)
    clocks=timing(out,c,recs)
    sp,st,data,failed=statistics(out,c,recs)
    model_names=list(recs)
    summary=[]
    scored={}
    scores=[]
    spectra=[]
    for m in ("public",*model_names):
        ok=~failed[m] if m!="public" else np.ones(COUNT,bool)
        size=int(ok.sum())
        r=errors(sp[m],sp["public"],st[m],st["public"],c.n)
        for i,k in enumerate(("omega1","velocity1","cc1")):
            r[k]=data[m+"_short"][:,i]
        scored[m]=r
        for i in range(COUNT):
            scores.append(dict(tag=m,trajectory=i,success=bool(ok[i]),**{
                   k:v[i] if ok[i] else None for k,v in r.items()}))
        stats={k:v[ok].mean() if size else None for k,v in r.items()}
        pooled=dict.fromkeys(["pooled_"+k for k in LOSSES])
        if size:
            a,b=sp[m][ok].mean(axis=0),sp["public"][ok].mean(axis=0)
            pooled.update({"pooled_"+k:v for k,v in zip(LOSSES,distance(a,b,c.n),strict=True)})
            for h in range(a.shape[-1]):
                spectra.append(dict(tag=m,successes=size,shell=h,E=a[0,h],Z=a[1,h],
                                    ref_E=b[0,h],ref_Z=b[1,h]))
        rows=recs.get(m,[])
        fail_steps=[int(t["failed_step"]) for t in rows if int(t["failed_step"])]
        summary.append(dict(tag=m,successes=size,failures=COUNT-size,
                     first_failure=min(fail_steps) if fail_steps else None,
                     projections=sum(int(t["rescales"]) for t in rows),
                     members_projected=sum(int(t["rescales"])>0 for t in rows),
                     min_factor=min((float(t["min_factor"]) for t in rows),default=1.),
                     capped=sum(int(t["capped_stages"]) for t in rows),
                     bound_excess=max((float(t["gap"]) for t in rows),default=0.),
                     **stats,**pooled))
    save(out/"cost.csv",list(clocks.values()))
    save(out/"scores.csv",scores)
    save(out/"means.csv",summary)
    save(out/"pooled.csv",spectra)

    risks=[]
    comparisons=[]
    for tag in (primary(c),"quick","strong_tail","band","wave_line","wave128",
                "wave_line128","larger_fast","line","balance"):
        if tag not in recs:
            continue
        for base in model_names:
            if tag==base:
                continue
            joint=~(failed[tag]|failed[base])
            q=dict(tag=tag,base=base,common=int(joint.sum()),
                   **signed_rates(failed[tag],failed[base]),
                   **compete(clocks[tag],clocks[base]))
            risks.append(q)
            if not joint.any():
                continue
            keys=(*LOSSES,"omega1",*(s+"_abs" for s in SCALARS),
                  *(s+"_drift_abs" for s in SCALARS[:4]))
            if tag!=primary(c):
                keys=keys[:4]
            for k in keys:
                r=paired(scored[tag][k][joint],scored[base][k][joint])
                comparisons.append(dict(tag=tag,base=base,metric=k,**r))
                if (k=="log_E" and tag==primary(c) and base in
                    ("ngm6","ngm4","visible","jh","wave_jh","sdmm2","ngmr","larger")):
                    print(c.name,tag,base,"common",q["common"],"wall",round(q["wall_s_ratio"],4),
                          *(round(r[k],6) for k in ("candidate","reference","low","high")))
    save(out/"survival.csv",risks)
    save(out/"pairs.csv",comparisons)


def main(out,keys,root,cache):
    if bool(root)!=bool(cache):
        raise ValueError("supply public and forecast paths together")
    if root:
        x,sha=open_record(root)
    for key in keys:
        c=case(key)
        if root:
            convert(x,sha,out/key,cache/key,c)
        tables(out/key,c)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--keys",nargs="+",choices=KEYS,default=KEYS)
    p.add_argument("--root",type=Path)
    p.add_argument("--cache",type=Path)
    main(**vars(p.parse_args()))
