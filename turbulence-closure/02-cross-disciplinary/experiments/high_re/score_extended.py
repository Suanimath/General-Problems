"""Additional and full cohorts. Never replace the frozen three-origin comparison."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from plan import PAIR,SIZES,STEP,settings,project,digest,array_id,save
from score_re import TRUTH,COUNT,check,costs
from metrics_long import (describe,distance,errors,reduce_window,first_step,SCALARS,
                          LOSSES,trap)
from blocks import PRIMARY,LENGTHS,intervals
from extended_store import full_grid

ORIGINAL=np.array(PAIR)
COHORTS={"added":~np.isin(np.arange(COUNT),ORIGINAL),"all":np.ones(COUNT,bool)}
CANDIDATES=("fast","quick","strong_tail","wave","band","line","balance")
METRICS=(*LOSSES,"omega1",*(k+"_abs" for k in SCALARS),
         *(k+"_drift_abs" for k in SCALARS))
REDUCED="expanded.npz"


def directory(folder,i):
    return folder if i in PAIR else folder/"extra17"


def identity(i,horizon):
    path=directory(TRUTH.parent,i)/"data"
    name=f"{i:02d}-dns"
    seal=path/(name+".complete.json")
    a=json.loads(seal.read_text())
    if (set(a["files"])!={name+".json",name+".npz"} or
            any(digest(path/key)!=value for key,value in a["files"].items())):
        raise ValueError((i,"changed reference data"))
    record=json.loads((path/(name+".json")).read_text())
    if (record["frame"]!=i or a["id"]!=record["id"] or
            a["status"]!=record["status"] or record["dt"]!=.0005 or
            record["gap"]*record["dt"]!=STEP or record["n"]!=1024):
        raise ValueError((i,"different experiment"))
    valid=bool(record["validated"] and a["status"]=="complete")
    if valid and (a["valid_rows"]!=horizon+1 or len(record["trace"])!=horizon+1
                    or record["executed"]!=100000 or record["rhs"]!=400000):
        raise ValueError((i,"incomplete time grid"))
    if not valid and i in PAIR:
        raise ValueError("required original reference is invalid")
    meta=dict(seal=digest(seal),verified=valid,status=a["status"])
    return a,record,meta


def references(folder,c,tracks):
    """Read only the visible, unfiltered band archived by the 1024^2 solver."""
    shape=(c.horizon+1,COUNT,c.n,1+c.n//2)
    ref=np.zeros(shape,dtype=np.complex128)
    ids={}
    for i in range(COUNT):
        a,log,m=identity(i,c.horizon)
        ids[str(i)]=m
        if not m["verified"]:
            continue
        p=directory(folder,i)/f"{i:02d}-dns"/"visible.npy"
        if digest(p)!=a["scratch_sha256"]["visible"]:
            raise ArithmeticError((i,"reference cache mismatch"))
        raw=np.load(p,allow_pickle=False,mmap_mode="r")
        if (raw.shape!=(c.horizon+1,128,65) or raw.dtype!=np.complex128
                or array_id(raw)!=log["visible_stack_id"]
                or array_id(project(raw,128))!=log["field_stack_id"]
                or any(r["step"]!=t*log["gap"] or r["t"]!=STEP*t or
                       array_id(raw[t])!=r["visible_id"] for t,r in enumerate(log["trace"]))):
            raise ValueError((i,"incorrect observable or sampling times"))
        ref[:,i]=project(raw,c.n)
        if array_id(ref[0,i])!=tracks["ngm6"][i]["input"]:
            raise ArithmeticError((i,"different starting field"))
    return ref,ids


def aggregate(spec,scalars,burn,ok):
    """All instantaneous arrays are already reduced, shape [time,id,...]."""
    if (len(spec)!=len(scalars) or (len(spec)-1-burn)%2 or len(spec)-1<=burn):
        raise ValueError("unequal windows")
    mid=(len(spec)-1+burn)//2
    a=trap(spec[burn:])
    b=np.stack([trap(scalars[w]) for w in
                (slice(burn,None),slice(burn,mid+1),slice(mid,None))],axis=1)
    a[~ok]=np.nan
    b[~ok]=np.nan
    return a,b


def summary_short(y,ref,ok):
    """Keep the primary score's rule: require the entire trajectory to be healthy."""
    # first_step reads only the second entry. Avoid materializing two full sequences.
    return first_step(np.broadcast_to(y,(2,*y.shape)),ref,ok)


def verify_arrays(sp,st,short,ok):
    for a in (sp,st,short):
        if not np.isfinite(a[ok]).all() or not np.isnan(a[~ok]).all():
            raise ValueError("incorrect missingness")
    if ((sp[ok]<0.).any() or not np.allclose(sp[ok].sum(axis=-1),st[ok,0,:2],
              rtol=1.e-12,atol=1.e-14) or
            not np.allclose(st[ok,0],st[ok,1:].mean(axis=1),rtol=1.e-12)):
        raise ArithmeticError("inconsistent moments")


def check_seal(out,c,markers):
    """Require all reference declarations even if a trajectory failed."""
    actual={str(i):identity(i,c.horizon)[-1] for i in range(COUNT)}
    if markers!=actual:
        raise ValueError("reference identifiers changed")
    if not (out/"reference.json").is_file():
        raise FileNotFoundError("score the primary trio first")
    first=json.loads((out/"reference.json").read_text())
    if (first["inputs"]!={f"{i:02d}-dns":markers[str(i)]["seal"] for i in PAIR}
            or first["seal"]!=digest(out/"complete.json")
            or first["reduced"]!=digest(out/"statistics.npz")):
        raise ValueError("primary archive changed")
    return np.array([markers[str(i)]["verified"] for i in range(COUNT)],bool)


def supplement(cache,header,name):
    path=cache/name
    if digest(path)!=header["supplemental"][name]:
        raise ValueError((name,"forecast summary changed"))
    return np.load(path,allow_pickle=False,mmap_mode="r")


def convert(out,c,folder,cache,header,tracks):
    ref,markers=references(folder,c,tracks)
    valid=check_seal(out,c,markers)
    obs={}
    a,b,_=reduce_window(ref,c.burn,valid)
    first=ref[1]
    # Compare DNS reduction against an independent full-complex convention.
    full=full_grid(c.n)
    worst=np.zeros(2)
    for raw in ref:
        x=np.ascontiguousarray(raw[valid])
        xx=describe(x)
        yy=full.snapshots(full.unpack(x))
        for i,(u,v) in enumerate(((xx[0][:,:,1:1+c.n//2],yy[0]),(xx[1],yy[1]))):
            if not np.allclose(u,v,atol=1.e-13,rtol=1.e-11):
                raise ArithmeticError("independent DNS reduction")
            worst[i]=max(worst[i],np.max(abs(u-v)))
    obs.update(dns_shells=a,dns_moments=b,dns_short=summary_short(first,ref,valid))
    ntime=c.horizon+1
    with np.load(out/"diagnostics.npz",allow_pickle=False) as qa:
        for m,rows in tracks.items():
            fail=np.array([int(r["failed_step"]) for r in rows])
            ok=valid&(fail==0)
            sp=supplement(cache,header,m+"-shells.npy")
            u=supplement(cache,header,m+"-first.npy")
            st=qa[m]
            if (sp.shape!=(ntime,COUNT,2,round(c.n/np.sqrt(2))+1)
                    or u.shape!=first.shape or sp.dtype!=np.float64 or u.dtype!=ref.dtype):
                raise ValueError("wrong supplemental dimensions")
            # The primary QA check authenticates this mask against each failure step.
            alive=np.isfinite(st[...,0])
            if (not np.isfinite(sp[alive]).all() or not np.isnan(sp[~alive]).all()
                    or (sp[alive]<0.).any() or np.any(u[~alive[1]]) or
                    not np.allclose(sp[alive].sum(axis=-1),st[alive][:,:2],
                                    rtol=1.e-12,atol=1.e-14)):
                raise ArithmeticError((m,"invalid spectrum or status"))
            if alive[1].any():
                raw=describe(u[alive[1]])[0]
                if not np.allclose(raw,sp[1,alive[1]],rtol=1.e-12,atol=1.e-14):
                    raise ArithmeticError((m,"different first step"))
            if not np.allclose(sp[0,valid],describe(ref[0,valid])[0],rtol=1.e-12,atol=1.e-14):
                raise ArithmeticError((m,"different initial field"))
            a,b=aggregate(sp,st,c.burn,ok)
            obs.update({m+"_shells":a,m+"_moments":b,m+"_short":summary_short(u,ref,ok)})
    match_primary(out,obs)
    np.savez_compressed(out/REDUCED,**obs)
    record=dict(references=markers,forecast=digest(out/"complete.json"),
                reduced=digest(out/REDUCED),primary=digest(out/"reference.json"),
                max_dns_spectrum=worst[0],max_dns_scalar=worst[1])
    (out/"expanded.json").write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")


def match_primary(out,arrays):
    with np.load(out/"statistics.npz",allow_pickle=False) as f:
        keys={k for k in f.files if not k.endswith("_history")}
        if keys!=set(arrays):
            raise ValueError("wrong comparison cohort")
        for k,a in arrays.items():
            if not np.allclose(f[k],a[ORIGINAL],rtol=1.e-12,atol=1.e-14,equal_nan=True):
                raise ArithmeticError((k,"disagreement with primary score"))


def open_summary(out,c,tracks):
    meta=json.loads((out/"expanded.json").read_text())
    available=check_seal(out,c,meta["references"])
    if (meta["forecast"]!=digest(out/"complete.json") or meta["reduced"]!=digest(out/REDUCED)
            or meta["primary"]!=digest(out/"reference.json")):
        raise ValueError("changed score inputs")
    with np.load(out/REDUCED,allow_pickle=False) as f:
        obs={k:f[k] for k in f.files}
    match_primary(out,obs)
    good={"dns":available}
    for m,rows in tracks.items():
        good[m]=available&np.array([not int(r["failed_step"]) for r in rows])
    for m,ok in good.items():
        verify_arrays(obs[m+"_shells"],obs[m+"_moments"],obs[m+"_short"],ok)
    return obs,good


def outcomes(c,obs,good,tracks):
    rows=[]
    group=[]
    pooled=[]
    values={}
    for m,ok in good.items():
        a,b=obs[m+"_shells"],obs["dns_shells"]
        st,truth=obs[m+"_moments"],obs["dns_moments"]
        v=errors(a,b,st,truth,c.n)
        for j,key in enumerate(("omega1","velocity1","cc1")):
            v[key]=obs[m+"_short"][:,j]
        for i,success in enumerate(ok):
            rows.append(dict(tag=m,trajectory=i,added=i not in PAIR,
                verified=bool(good["dns"][i]),success=bool(success),
                failed_step=None if m=="dns" else int(tracks[m][i]["failed_step"]),
                **{k:y[i] if success else None for k,y in v.items()}))
        for cohort,ids in COHORTS.items():
            selected=ids&ok
            count=int(selected.sum())
            total=int(ids.sum())
            pool=dict.fromkeys(("pooled_"+k for k in LOSSES))
            if count:
                left,right=a[selected].mean(axis=0),b[selected].mean(axis=0)
                pool.update({"pooled_"+k:x for k,x in zip(LOSSES,distance(left,right,c.n),strict=True)})
                for j in range(left.shape[-1]):
                    pooled.append(dict(tag=m,cohort=cohort,successes=count,shell=j,
                           E=left[0,j],Z=left[1,j],ref_E=right[0,j],ref_Z=right[1,j]))
            group.append(dict(tag=m,cohort=cohort,total=total,
                     available=int((good["dns"]&ids).sum()),paired_successes=count,
                     **{k:y[selected].mean() if count else None for k,y in v.items()},**pool))
        values[m]=v
    return values,rows,group,pooled


def differences(x,y,mask):
    a,b=x[mask],y[mask]
    d=b-a
    if not d.size or not np.isfinite(d).all():
        raise ValueError("missing or non-finite pairs")
    return dict(common=len(a),candidate=a.mean(),reference=b.mean(),gain=d.mean(),
                reduction_pct=100*d.mean()/b.mean() if b.mean()>0 else None,
                wins=int((d>0.).sum()),ties=int((d==0.).sum()),losses=int((d<0.).sum()))


def compare(values,good,models,choices=CANDIDATES,metrics=METRICS):
    """No post-hoc reselection of frame order, model-specific windows, or block size."""
    detail=[]
    diff=[]
    masks=[]
    for cohort,ids in COHORTS.items():
        for name in choices:
            for base in models:
                selected=good[name]&good[base]&ids
                if name==base or not selected.any():
                    continue
                for metric in metrics:
                    x,y=values[name][metric],values[base][metric]
                    detail.append(dict(tag=name,base=base,cohort=cohort,metric=metric,
                                       **differences(x,y,selected)))
                    diff.append(y-x)
                    masks.append(selected)
    if not detail:
        raise ArithmeticError("no common observations")
    delta=np.stack(diff,axis=1)
    mask=np.stack(masks,axis=1)
    main=[]
    sensitivity=[]
    for length in LENGTHS:
        # Primary block for every outcome. Other lengths for the four main errors.
        cols=np.array([i for i,row in enumerate(detail)
                       if length==PRIMARY or row["metric"] in (*LOSSES,"omega1")],dtype=int)
        if not len(cols):
            continue
        qs=intervals(delta[:,cols],mask[:,cols],length)
        for i,r in zip(cols,qs,strict=True):
            row=detail[i]
            if length==PRIMARY:
                main.append({**row,**r})
            if row["metric"] in (*LOSSES,"omega1"):
                sensitivity.append({k:row[k] for k in ("tag","base","cohort","metric","common","gain")}|r)
    return main,sensitivity


def tables(out,c,tracks):
    obs,good=open_summary(out,c,tracks)
    q,rows,means,pool=outcomes(c,obs,good,tracks)
    comparisons,blocks=compare(q,good,tracks)
    for key,data in (("scores",rows),("means",means),("pooled",pool),("pairs",comparisons),
                     ("blocks",blocks)):
        save(out/("expanded_"+key+".csv"),data)
    for r in comparisons:
        if (r["cohort"]=="all" and r["metric"]=="log_E" and r["tag"]=="fast"
                and r["base"] in ("ngm6","jh","ngmr","visible","band")):
            print(c.n,r["base"],*(r[k] for k in ("common","candidate","reference","low","high","wins")),
                  flush=True)


def main(out,folder,cache,sizes):
    if bool(folder)!=bool(cache):
        raise ValueError("supply both cache directories or neither")
    for n in sizes:
        c=settings(n)
        dst=out/str(n)
        info,tracks=check(dst,c)
        costs(dst,c,tracks)
        if folder:
            convert(dst,c,folder,cache/str(n),info,tracks)
        tables(dst,c,tracks)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--folder",type=Path)
    p.add_argument("--cache",type=Path)
    p.add_argument("--sizes",nargs="+",type=int,choices=SIZES,default=SIZES)
    main(**vars(p.parse_args()))
