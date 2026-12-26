"""Open only sealed windows, cross-check costs and reconstruct all observables offline."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from scipy.stats import beta
from competition import (SEED,window,order,trials,raw_source,initial,status,
        LOCAL,FullGrid,verify_pair,array_id,digest,H)
from schedule import save,read,lowpass
from metrics_long import (describe,errors,distance,first_step,LOSSES,SCALARS,signed_rates)
from paired import paired,trap
from diagnose import blocks,profile

TIMERS=("wall_s","device_s","fft_units")


def verify_ledger(out,c,jobs,cfg):
    info=json.loads((out/"complete.json").read_text())
    if not {"run.json","times.csv","tracks.csv","setup.csv"}<=info["data"].keys():
        raise ValueError("incomplete seal")
    for f,h in info["data"].items():
        if digest(out/f)!=h:
            raise ValueError(("file hash",f))
    header=json.loads((out/"run.json").read_text())
    if (header["config"]!=cfg or header["step_duration"]!=H or header["seed"]!=SEED or
            [r["trajectory"] for r in header["ids"]]!=list(c.ids()) or
            any(digest(LOCAL/f)!=v for f,v in header["code"].items())):
        raise ValueError("source, configuration or clock changed")
    times=read(out/"times.csv")
    setup=read(out/"setup.csv")
    tracks=read(out/"tracks.csv")
    if (len(times)!=len(c.blocks())*len(jobs) or len(tracks)!=len(jobs)*c.count
            or [r["tag"] for r in setup]!=list(jobs)):
        raise ValueError("wrong record count")
    records={m:[r for r in tracks if r["tag"]==m] for m in jobs}
    for m,j in jobs.items():
        if len(records[m])!=c.count:
            raise ValueError("incomplete trajectory list")
        for h,r in zip(header["ids"],records[m],strict=True):
            if any(str(h[k])!=r[k] for k in h):
                raise ValueError("input changed")
            f=int(r["failed_step"])
            u=float(r["failed_time"]) if r["failed_time"] else None
            if (not 0<=f<=j.steps(c.horizon) or u!=j.first_time(f)
                    or int(r["steps_done"])!=(f or j.steps(c.horizon))):
                raise ValueError("invalid final status")
    previous={}
    for b,(t,nf) in enumerate(c.blocks()):
        for slot,m in enumerate(order(c,jobs,b)):
            j=jobs[m]
            r=times[b*len(jobs)+slot]
            failed=sum(0<int(v["failed_step"])<=j.steps(t+nf) for v in records[m])
            expected=dict(tag=m,block=b,slot=slot,start=t,frames=nf,k=j.rate(t),
                          batch=c.count,steps_done=j.steps(t+nf),failed=failed)
            if (any(r[k]!=str(v) for k,v in expected.items()) or
                    float(r["dt"])!=H/j.rate(t) or
                    abs(float(r["fft_units"])/(j.rate(t)*j.fft(c.n)*nf*c.count)-1)>1.e-12
                    or (b and previous[m]!=r["first"])):
                raise ValueError((b,m,"incorrect time block"))
            for clock,extra in (("wall_s","transfer_s"),("device_s","transfer_device_s")):
                a,u=float(r[clock]),float(r[extra])
                if (not 0<a<1e6 or not 0<=u<=a or
                      (not (t and t==j.pulse) and u) or
                      (clock=="wall_s" and t==j.pulse and t and not u)):
                    raise ValueError((b,m,clock,"unexpected duration"))
            previous[m]=r["last"]
    resources={}
    detail={}
    for j,r in zip(jobs.values(),setup,strict=True):
        m=j.tag
        if (int(r["k"])!=j.k or int(r["pulse"])!=j.pulse or
            int(r["steps"])!=j.steps(c.horizon) or
            not np.isclose(float(r["fft_units"]),j.work(c.n,c.horizon)*c.count,rtol=1.e-12)):
            raise ValueError("wrong execution plan")
        d=[e for e in times if e["tag"]==m]
        sums=dict(tag=m,steps=j.steps(c.horizon),setup_s=float(r["setup_s"]),
                  buffers_MiB=int(r["buffer_bytes"])/2**20)
        for k in (*TIMERS,"transfer_s","transfer_device_s"):
            sums[k]=sum(float(q[k]) for q in d)
        sums.update(job_s=sums["wall_s"]+sums["setup_s"],
                    member_wall_ms_per_time=sums["wall_s"]*1000/(c.horizon*c.count*H))
        resources[m]=sums
        detail[m]=d
    return header,records,resources,detail


def reduce_group(shells,stats,one,actual,ok,c):
    """Only full-window finishers contribute to scores or averages."""
    z=1+c.horizon
    h=c.burn
    mid=(z-1+h)//2
    if (len(ok)!=c.count or len(shells)!=z or len(stats)!=z or (z-1-h)%2 or
            not np.isfinite(stats[:,ok]).all() or not np.isfinite(shells[:,ok]).all()):
        raise ValueError("incomplete observations")
    def average(a):
        out=np.full((c.count,3,*a.shape[2:]),np.nan)
        out[ok]=np.stack([trap(v[:,ok]) for v in (a[h:],a[h:mid+1],a[mid:])],axis=1)
        return out
    history=stats[:,ok].mean(axis=1) if ok.any() else np.full((z,len(SCALARS)),np.nan)
    def pair(x):
        return np.broadcast_to(x,(2,*x.shape))
    early=first_step(pair(one),pair(actual),ok)
    return dict(spectrum=average(shells),moments=average(stats),first=early,history=history)


def observed(source,c,full):
    # One reference member at a time. Independently transform x,y and y,x layouts.
    spectra=[]
    moments=[]
    one=[]
    rows=[]
    for i in c.ids():
        a=source[i][c.origin:c.origin+c.horizon+1]
        w=np.stack([lowpass(frame,c.n) for frame in a])
        s,t=describe(w)
        x=full.reference(a)
        v,r=full.snapshots(x)
        field=verify_pair(full.unpack(w),x)
        sd=verify_pair(v,s[:,:,1:1+c.n//2])
        md=verify_pair(r,t)
        rows.append(dict(trajectory=i,sha=array_id(a),max_field=field,max_shell=sd,max_moment=md))
        one.append(w[1])
        spectra.append(s)
        moments.append(t)
    return (np.stack(spectra,axis=1),np.stack(moments,axis=1),np.stack(one)),rows


def recovered(cache,c,j,records,times,initial_moments):
    shells=[initial_moments[0][None]]
    moments=[initial_moments[1][None]]
    active=np.ones(c.count,bool)
    f=np.array([int(r["failed_step"]) for r in records])
    for b,(r,(t,nf)) in enumerate(zip(times,c.blocks(),strict=True)):
        path=cache/f"{j.tag}-{b:03d}.npz"
        if digest(path)!=r["reduced"]:
            raise ValueError("changed prediction")
        with np.load(path,allow_pickle=False) as z:
            if not b:
                one=z["one"]
            s,q,u,o=z["shells"],z["moments"],z["alive"],z["monitor"]
            for i,v in enumerate(o):
                d=status(j,v,t+nf)
                if d["failed_step"]!=(f[i] if f[i]<=j.steps(t+nf) else 0):
                    raise ValueError((j.tag,b,i,"failure mismatch"))
                if (t+nf==c.horizon and any(
                       ("" if val is None else str(val))!=records[i][key] for key,val in d.items())):
                    raise ValueError("different final sample")
            expected=np.array([(f==0)|(f>j.steps(h)) for h in range(t+1,t+nf+1)])
            if (not np.array_equal(u,expected) or np.any(~active & u[0]) or
                   not np.isfinite(s[u]).all() or not np.isfinite(q[u]).all()
                   or not np.isnan(q[~u]).all() or not np.isnan(s[~u]).all() or
                   not np.array_equal(z["checks"].max(axis=0),[float(r[k]) for k in
                         ("spectrum_check","moments_check","peak_sample","hermitian")])):
                raise ValueError("invalid active mask or cross-checks")
            active=u[-1]
            shells.append(s)
            moments.append(q)
    return np.concatenate(shells),np.concatenate(moments),one


def pack(c,out,cache,root,jobs,header,records,times):
    src,h=raw_source(root,c)
    w,ids=initial(src,c)
    if h!=header["source"] or array_id(w)!=header["input"] or ids!=header["ids"]:
        raise ValueError("wrong observation source")
    full=FullGrid(c.n,c.cells)
    (s,t,u),rows=observed(src,c,full)
    save(out/"reference.csv",rows)
    compact={}
    init=describe(w)
    for m in ("public",*jobs):
        if m=="public":
            sp,st,one=s,t,u
            ok=np.ones(c.count,bool)
        else:
            sp,st,one=recovered(cache,c,jobs[m],records[m],times[m],init)
            ok=np.array([not int(r["failed_step"]) for r in records[m]])
        v=reduce_group(sp,st,one,u,ok,c)
        compact.update({m+"_"+k:a for k,a in v.items()})
        print(c.name,m,int(ok.sum()),flush=True)
    dest=out/"statistics.npz"
    np.savez_compressed(dest,**compact)
    (out/"statistics.sha256").write_text(digest(dest)+"  statistics.npz\n")


def risk_interval(k,n):
    """Clopper--Pearson under an independent Bernoulli hypothesis. Descriptive only."""
    if not 0<=k<=n or not n:
        raise ValueError("invalid count")
    return (float(beta.ppf(.025,k,n+1-k)) if k else 0.,
            float(beta.ppf(.975,k+1,n-k)) if k<n else 1.)


def ranking(a,b,f,g):
    both=~(f|g)
    wins=int((~f&g).sum()+(a[both]<b[both]).sum())
    losses=int((f&~g).sum()+(a[both]>b[both]).sum())
    return dict(wins=wins,ties=len(f)-wins-losses,losses=losses,
                ordered_fraction=wins/len(f),both_failed=int((f&g).sum()))


def costs(r,s):
    return dict(**{k+"_ratio":r[k]/s[k] for k in (*TIMERS,"job_s")},
                within=all(r[k]<=s[k] for k in TIMERS))


@lru_cache(2)
def clock_plan(n,start_steps):
    # Preserve the expensive prefix and irregular block lengths in each draw.
    groups=[]
    for a,b in zip((0,*start_steps),(*start_steps,n),strict=True):
        w=blocks(b-a,width=min(4,b-a),seed=261226+a)
        groups.append(w+a)
    return np.concatenate(groups,axis=1)


def clock_ratio(j,k,left,right):
    segments=tuple(sorted({b for b,r in enumerate(left) if b and
               (int(r["start"]) in (j.pulse,k.pulse) or
                r["frames"]!=left[b-1]["frames"])}))
    idx=clock_plan(len(left),segments)
    a,b=(np.array([float(q["wall_s"]) for q in e]) for e in (left,right))
    lo,hi=np.quantile(a[idx].sum(axis=1)/b[idx].sum(axis=1),[.025,.975])
    return dict(wall_lo=lo,wall_hi=hi)


def summarize(c,out,jobs,records,resources):
    path=out/"statistics.npz"
    if digest(path)!=(out/"statistics.sha256").read_text().split()[0]:
        raise ValueError("wrong compact archive")
    with np.load(path,allow_pickle=False) as p:
        data={m:p[m] for m in p.files}
    ref=data["public_spectrum"]
    truth=data["public_moments"]
    failed={}
    scores={}
    summary=[]
    rows=[]
    bands=[]
    pooled=[]
    for m in ("public",*jobs):
        failures=np.array([int(r["failed_step"])>0 for r in records.get(m,())])
        if m=="public":
            failures=np.zeros(c.count,bool)
        failed[m]=failures
        ok=~failures
        n=int(ok.sum())
        sp=data[m+"_spectrum"]
        st=data[m+"_moments"]
        if (any(not np.isfinite(q[ok]).all() or not np.isnan(q[~ok]).all()
                for q in (st,sp,data[m+"_first"])) or
            any(not np.allclose(q[ok,0],q[ok,1:].mean(axis=1),rtol=2.e-12,atol=1.e-14)
                for q in (st,sp)) or
            not np.allclose(sp[ok].sum(axis=-1),st[ok,:,:2],rtol=1.e-12,atol=1.e-14)):
            raise ArithmeticError((m,"inconsistent observations"))
        v=errors(sp[:,0],ref[:,0],st,truth,c.n)
        for l,t in enumerate(("omega1","velocity1","cc1")):
            v[t]=data[m+"_first"][:,l]
        for l,t in enumerate(("early","late"),1):
            v[t+"_log_E"]=distance(sp[:,l],ref[:,l],c.n)[:,0]
        scores[m]=v
        for k,i in enumerate(c.ids()):
            rows.append(dict(tag=m,trajectory=i,success=bool(ok[k]),
                 **{key:val[k] if ok[k] else None for key,val in v.items()}))
        totals=dict.fromkeys(["pooled_"+k for k in LOSSES])
        if n:
            a,b=sp[ok,0],ref[ok,0]
            for r in profile(a,b,c.n):
                bands.append(dict(tag=m,successes=n,**r))
            a,b=a.mean(axis=0),b.mean(axis=0)
            totals.update({"pooled_"+k:val for k,val in zip(LOSSES,distance(a,b,c.n),strict=True)})
            for r in range(a.shape[-1]):
                pooled.append(dict(tag=m,shell=r,E=a[0,r],Z=a[1,r],ref_E=b[0,r],ref_Z=b[1,r]))
        rec=records.get(m,[])
        f=[float(r["failed_time"]) for r in rec if r["failed_time"]]
        lo,hi=risk_interval(c.count-n,c.count)
        summary.append(dict(tag=m,successes=n,failures=c.count-n,rate=(c.count-n)/c.count,
              rate_lo=lo,rate_hi=hi,first_failure=min(f,default=None),
              projected=sum(int(r["rescales"])>0 for r in rec),
              projects=sum(int(r["rescales"]) for r in rec),
              min_factor=min((float(r["min_factor"]) for r in rec),default=1.),
              **{k:arr[ok].mean() if n else None for k,arr in v.items()},**totals))
    save(out/"cost.csv",list(resources.values()))
    save(out/"scores.csv",rows)
    save(out/"means.csv",summary)
    save(out/"bands.csv",bands)
    save(out/"pooled.csv",pooled)
    return scores,failed


def comparisons(out,c,jobs,cfg,resources,times,scores,failed):
    main=cfg["primary"]
    risks=[]
    pairs=[]
    # All directional pairs. Extra diagnostics restricted to the named candidates.
    for name,j in jobs.items():
        for base,k in jobs.items():
            if base==name:
                continue
            x,y=failed[name],failed[base]
            joint=~(x|y)
            a,b=scores[name],scores[base]
            mark=name==main and base in cfg["comparators"]
            r=dict(tag=name,base=base,primary=mark,common=int(joint.sum()),
                   **signed_rates(x,y),**costs(resources[name],resources[base]),
                   **ranking(a["log_E"],b["log_E"],x,y),wall_lo=None,wall_hi=None)
            if name in cfg["detail"]:
                r.update(clock_ratio(j,k,times[name],times[base]))
            risks.append(r)
            if mark:
                print(c.name,name,"vs",base,r["within"],"failure",int(x.sum()),int(y.sum()),
                     "ordered",r["wins"],r["losses"],flush=True)
            if not np.any(joint):
                continue
            keys=(*LOSSES,"omega1","early_log_E","late_log_E",
                  *(s+"_abs" for s in SCALARS),*(s+"_drift_abs" for s in SCALARS[:4]))
            if name not in cfg["detail"]:
                keys=("log_E",)
            for metric in keys:
                z=paired(a[metric][joint],b[metric][joint])
                pairs.append(dict(tag=name,base=base,primary=mark,metric=metric,**z))
                if mark and metric=="log_E":
                    print("log_E",*(round(z[t],6) if z[t] is not None else "undefined"
                         for t in ("candidate","reference","low","high","reduction_pct")),flush=True)
    save(out/"survival.csv",risks)
    save(out/"pairs.csv",pairs)


def main(out,keys,root,cache):
    if bool(root)!=bool(cache):
        raise ValueError("supply both data directories or neither")
    for key in keys:
        dst=out/key
        c=window(key)
        jobs,cfg=trials(c)
        info,records,resources,times=verify_ledger(dst,c,jobs,cfg)
        if root:
            pack(c,dst,cache/key,root,jobs,info,records,times)
        scores,failed=summarize(c,dst,jobs,records,resources)
        comparisons(dst,c,jobs,cfg,resources,times,scores,failed)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--root",type=Path)
    p.add_argument("--cache",type=Path)
    p.add_argument("--keys",nargs="+",required=True)
    main(**vars(p.parse_args()))
