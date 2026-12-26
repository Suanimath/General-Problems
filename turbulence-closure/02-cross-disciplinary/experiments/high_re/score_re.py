"""Validate all twenty monitors and compare only members with matched reference DNS."""
from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from plan import (PAIR,STEP,MASTER,HERE,SIZES,settings,jobs,sequence,units,project,
                  array_id,digest,save,read)
from metrics_long import (reduce_window,errors,first_step,SCALARS,distance,
                          LOSSES,signed_rates)
from score import compete

TRUTH=HERE.parent/"reference50"/"rk"/"data"
COUNT=20
CHECKS=("run.json","times.csv","setup.csv","tracks.csv","diagnostics.npz")


def check(out,c):
    info=json.loads((out/"complete.json").read_text())
    meta=json.loads((out/"run.json").read_text())
    models=jobs(c)
    if (set(info["data"])!=set(CHECKS) or
            any(digest(out/k)!=v for k,v in info["data"].items()) or
            set(info["hashes"])!=set(models) or meta["condition"]!=asdict(c) or
            meta["jobs"]!=[asdict(j) for j in models.values()] or
            meta["paired"]!=list(PAIR) or meta["interval"]!=STEP):
        raise ValueError("high-Re protocol or archive changed")
    records=read(out/"tracks.csv")
    tracks={tag:[r for r in records if r["tag"]==tag] for tag in models}
    if len(records)!=COUNT*len(models):
        raise ValueError("track count")
    init=[]
    for i in range(COUNT):
        j=json.loads((MASTER/f"frame_{i:02d}"/"input.json").read_text())
        if meta["source"]!=j["setup"]["file_sha256"]:
            raise ValueError("not Case 1")
        init.append(j)
    with np.load(out/"diagnostics.npz",allow_pickle=False) as history:
        if set(history.files)!=set(models):
            raise ArithmeticError("missing scalar histories")
        for m,rows in tracks.items():
            k=models[m].k
            u=history[m]
            if ([int(r["trajectory"]) for r in rows]!=list(range(COUNT))
                    or u.shape!=(c.horizon+1,COUNT,len(SCALARS))):
                raise ValueError((m,"wrong archive dimensions/order"))
            for i,r in enumerate(rows):
                fail=int(r["failed_step"])
                if (not 0<=fail<=c.horizon*k or int(r["steps_done"])!=(fail or c.horizon*k)
                        or not 0.<float(r["min_factor"])<=1.
                        or (not fail and float(r["peak"])>1.e4)
                        or r["raw"]!=init[i]["info"]["raw_sha256"]
                        or r["input"]!=tracks["ngm6"][i]["input"]
                        or (c.n==128 and r["input"]!=init[i]["w0_id"])):
                    raise ArithmeticError((m,i,"inconsistent job status"))
                end=(fail+k-1)//k if fail else c.horizon+1
                if (not np.isfinite(u[:end,i]).all() or not np.isnan(u[end:,i]).all()
                        or np.any(u[:end,i,:2]>100*u[0,i,:2])):
                    raise ArithmeticError((m,i,"health monitor mismatch"))
    return info,tracks


def reference(folder,c,tracks):
    ref=[]
    ids={}
    for i in PAIR:
        tag=f"{i:02d}-dns"
        seal=TRUTH/(tag+".complete.json")
        meta=json.loads(seal.read_text())
        path=folder/tag/"visible.npy"
        if (meta["status"]!="complete" or meta["valid_rows"]!=c.horizon+1 or
                digest(path)!=meta["scratch_sha256"]["visible"]
                or any(digest(TRUTH/f)!=h for f,h in meta["files"].items())):
            raise ValueError((tag,"unsealed DNS"))
        log=json.loads((TRUTH/(tag+".json")).read_text())
        w=np.load(path,mmap_mode="r",allow_pickle=False)
        if (not log["validated"] or log["id"]!=meta["id"] or log["dt"]!=.0005
                or log["gap"]*log["dt"]!=STEP or log["executed"]!=100000 or
                w.shape!=(c.horizon+1,128,65) or w.dtype!=np.complex128 or
                array_id(w)!=log["visible_stack_id"] or
                array_id(project(w,128))!=log["field_stack_id"]):
            raise ValueError((tag,"unverified or inconsistent reference"))
        z=project(w,c.n)
        if array_id(z[0])!=tracks["ngm6"][i]["input"]:
            raise ArithmeticError("LES and DNS starts do not match")
        ref.append(z)
        ids[tag]=digest(seal)
    return np.stack(ref,axis=1),ids


def convert(out,c,folder,cache):
    info,tracks=check(out,c)
    ref,ids=reference(folder,c,tracks)
    arrays={}
    with np.load(out/"diagnostics.npz",allow_pickle=False) as qa:
        for m in ("dns",*tracks):
            if m=="dns":
                w=ref
                ok=np.ones(len(PAIR),bool)
            else:
                f=cache/(m+".npy")
                if digest(f)!=info["hashes"][m]:
                    raise ValueError((m,"wrong prediction"))
                w=np.load(f,allow_pickle=False,mmap_mode="r")
                if w.shape!=ref.shape or not np.array_equal(w[0],ref[0]):
                    raise ArithmeticError((m,"unmatched field"))
                ok=np.array([not int(tracks[m][i]["failed_step"]) for i in PAIR])
                if np.any(w[-1,~ok]):
                    raise ArithmeticError((m,"not latched"))
            sp,st,h=reduce_window(w,c.burn,ok)
            if m!="dns" and ok.any() and not np.allclose(
                    h,qa[m][:,np.array(PAIR)[ok]].mean(axis=1),rtol=1.e-12,atol=1.e-14):
                raise ArithmeticError((m,"different measured scalars"))
            arrays.update({m+"_shells":sp,m+"_moments":st,m+"_history":h,
                           m+"_short":first_step(w,ref,ok)})
    np.savez_compressed(out/"statistics.npz",**arrays)
    pub=dict(inputs=ids,seal=digest(out/"complete.json"),reduced=digest(out/"statistics.npz"))
    (out/"reference.json").write_text(json.dumps(pub,indent=2,sort_keys=True)+"\n")


def costs(out,c,tracks):
    models=jobs(c)
    setup=read(out/"setup.csv")
    rows=read(out/"times.csv")
    if [t["tag"] for t in setup]!=list(models) or len(rows)!=len(models)*c.blocks:
        raise ValueError("incomplete timing")
    for b in range(c.blocks):
        for s,m in enumerate(sequence(c,b)):
            j=models[m]
            r=rows[b*len(models)+s]
            failures=sum(0<int(v["failed_step"])<=j.k*c.block*(b+1) for v in tracks[m])
            if (int(r["block"])!=b or int(r["slot"])!=s or r["tag"]!=m or
                    int(r["k"])!=j.k or float(r["dt"])!=STEP/j.k or
                    int(r["batch"])!=COUNT or int(r["failed"])!=failures or
                    not np.isclose(float(r["fft_units"]),units(c,j)*COUNT*c.block,rtol=1.e-12)
                    or min(float(r[k]) for k in ("device_s","wall_s"))<=0.):
                raise ValueError((b,m,"schedule or work changed"))
    def series(m,k):
        return np.array([float(e[k]) for e in rows if e["tag"]==m])
    times={}
    for m,s in zip(models,setup,strict=True):
        vals=dict(tag=m,native=c.n,steps=models[m].k,setup_s=float(s["setup_s"]),
                  buffers_MiB=int(s["buffer_bytes"])/2**20)
        for k in ("device_s","wall_s","fft_units"):
            t=series(m,k)
            base=series("ngm6",k)
            lo,med,hi=np.quantile(t/base,[.1,.5,.9])
            vals.update({k:t.sum(),k+"_vs6":t.sum()/base.sum(),k+"_p10":lo,
                         k+"_median":med,k+"_p90":hi})
        vals["job_s"]=vals["wall_s"]+vals["setup_s"]
        vals["member_wall_ms_per_time"]=vals["wall_s"]*1000/(COUNT*c.horizon*STEP)
        times[m]=vals
    return times


def measured(out,c):
    """This part is defined even if the new reference fails a check."""
    _,tracks=check(out,c)
    clocks=costs(out,c,tracks)
    failed={m:np.array([int(r["failed_step"])>0 for r in rows]) for m,rows in tracks.items()}
    monitor=[]
    for m,rows in tracks.items():
        steps=[int(r["failed_step"]) for r in rows if int(r["failed_step"])]
        monitor.append(dict(tag=m,successes=COUNT-len(steps),failures=len(steps),
               first_failure=min(steps) if steps else None,
               projections=sum(int(t["rescales"]) for t in rows),
               members_projected=sum(int(t["rescales"])>0 for t in rows),
               min_factor=min(float(t["min_factor"]) for t in rows),
               capped=sum(int(t["capped_stages"]) for t in rows),
               bound_excess=max(float(t["gap"]) for t in rows)))
    survival=[]
    for tag in ("fast","quick","strong_tail","wave","band","balance","line"):
        for base in tracks:
            if base==tag:
                continue
            ok=~(failed[tag]|failed[base])
            survival.append(dict(tag=tag,base=base,common=int(ok.sum()),
                     paired_available=int(ok[list(PAIR)].sum()),
                     **signed_rates(failed[tag],failed[base]),**compete(clocks[tag],clocks[base])))
    save(out/"monitor.csv",monitor)
    save(out/"cost.csv",list(clocks.values()))
    save(out/"survival.csv",survival)
    return failed


def describe_pair(x,y,ids):
    if x.shape!=y.shape or len(x)!=len(ids) or not len(ids):
        raise ValueError("empty or unpaired estimate")
    d=y-x
    leave={f"omit_{i:02d}":float(d[ids!=i].mean()) if len(d)>1 and i in ids else None
           for i in PAIR}
    return dict(common=len(d),candidate=x.mean(),reference=y.mean(),gain=d.mean(),
                reduction_pct=100*d.mean()/y.mean() if y.mean()>0 else None,
                wins=int((d>0).sum()),losses=int((d<0).sum()),**leave)


def tables(out,c,failed):
    z=out/"statistics.npz"
    provenance=json.loads((out/"reference.json").read_text())
    if (provenance["seal"]!=digest(out/"complete.json") or provenance["reduced"]!=digest(z)
            or set(provenance["inputs"])!={f"{i:02d}-dns" for i in PAIR}
            or any(digest(TRUTH/(k+".complete.json"))!=s
                   for k,s in provenance["inputs"].items())):
        raise ValueError("reference or forecast data changed")
    with np.load(z,allow_pickle=False) as f:
        data={k:f[k] for k in f.files}
    sp={m:data[m+"_shells"] for m in ("dns",*failed)}
    st={m:data[m+"_moments"] for m in sp}
    good={m:~v[list(PAIR)] for m,v in failed.items()}
    good["dns"]=np.ones(len(PAIR),bool)
    means=[]
    values={}
    scores=[]
    spectra=[]
    for m in sp:
        ok=good[m]
        if (not np.isfinite(sp[m][ok]).all() or not np.isfinite(st[m][ok]).all()
                or np.isfinite(sp[m][~ok]).any() or np.isfinite(st[m][~ok]).any()
                or not np.allclose(sp[m][ok].sum(axis=-1),st[m][ok,0,:2],rtol=1.e-12,atol=1.e-14)
                or not np.allclose(st[m][ok,0],st[m][ok,1:].mean(axis=1),rtol=1.e-12)):
            raise ArithmeticError((m,"invalid statistics"))
        q=errors(sp[m],sp["dns"],st[m],st["dns"],c.n)
        for j,k in enumerate(("omega1","velocity1","cc1")):
            q[k]=data[m+"_short"][:,j]
        values[m]=q
        for pos,i in enumerate(PAIR):
            scores.append(dict(tag=m,trajectory=i,success=bool(ok[pos]),**{
                               k:v[pos] if ok[pos] else None for k,v in q.items()}))
        p={k:v[ok].mean() if ok.any() else None for k,v in q.items()}
        pool=dict.fromkeys(["pooled_"+k for k in LOSSES])
        if ok.any():
            a,b=sp[m][ok].mean(axis=0),sp["dns"][ok].mean(axis=0)
            pool.update({"pooled_"+k:v for k,v in zip(LOSSES,distance(a,b,c.n),strict=True)})
            for h in range(a.shape[-1]):
                spectra.append(dict(tag=m,successes=int(ok.sum()),shell=h,E=a[0,h],Z=a[1,h],
                                     ref_E=b[0,h],ref_Z=b[1,h]))
        means.append(dict(tag=m,paired_successes=int(ok.sum()),paired_failures=int((~ok).sum()),
                          **p,**pool))
    save(out/"means.csv",means)
    save(out/"pooled.csv",spectra)
    save(out/"scores.csv",scores)
    compare=[]
    for tag in ("fast","quick","strong_tail","wave","band","balance","line"):
        keys=(*LOSSES,"omega1",*(s+"_abs" for s in SCALARS),
              *(s+"_drift_abs" for s in SCALARS[:4]))
        for base in failed:
            common=good[tag]&good[base]
            if base==tag or not common.any():
                continue
            for k in (keys if tag=="fast" else keys[:4]):
                q=describe_pair(values[tag][k][common],values[base][k][common],np.array(PAIR)[common])
                compare.append(dict(tag=tag,base=base,metric=k,**q))
                if tag=="fast" and k=="log_E":
                    print(c.n,base,q["common"],q["candidate"],q["reference"],q["gain"])
    if compare:
        save(out/"pairs.csv",compare)


def main(folder,cache,out,sizes,only_monitors):
    if bool(folder)!=bool(cache):
        raise ValueError("supply DNS and forecasts together")
    for n in sizes:
        c=settings(n)
        dst=out/str(n)
        fail=measured(dst,c)
        if only_monitors:
            continue
        if folder:
            convert(dst,c,folder,cache/str(n))
        tables(dst,c,fail)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--folder",type=Path)
    p.add_argument("--cache",type=Path)
    p.add_argument("--sizes",type=int,nargs="+",choices=SIZES,default=SIZES)
    p.add_argument("--only-monitors",action="store_true")
    main(**vars(p.parse_args()))
