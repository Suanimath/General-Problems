"""Paired, interleaved blocks in one CUDA context. No future observations."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter
import json
import numpy as np
from rules import (CASES,HERE,SEED,H,step_count,order,digest,array_id,common,
                   save,weights)
from competition_set import required,pins,load_input
from backend import (Executor,compile_plan,after_recovery,save_state,restore,
                     publish,device_info,cp)
from bridge import Inference,precision
from competition import summarize_native,FullGrid,save_fields
from release import conservative
from march import monitor,sources
from records import audit_status


def stamp(c):
    files=pins(c)
    other=sources(common.KEYS["whole"])
    files.update({"../transport/"+key:sha for key,sha in other.items()})
    return files


def neural(e,x,t,n):
    """Give the raw LI monitor the same columns as the finite-spectral status."""
    y,aux,timer=e.block(x,t,n)
    bad=aux["bad"].astype(int)
    o=np.zeros((len(bad),24))
    o[:,4]=np.where(bad!=0,bad,step_count(t+n))
    o[:,5]=bad
    # This bound is never compared with measured Fourier peaks as a point estimate.
    o[:,6]=np.where(bad!=0,1.e120,aux["bound"])
    o[:,8]=1.
    o[:,11]=aux["speed"]
    o[:,12]=aux["max_roundoff"]
    return y,o,timer,aux["raw"]


def summarize(c,j,t,y,o,base,full,raw):
    bad=o[:,5].astype(int)
    clocks=np.array([j.steps(s) for s in range(t+1,t+len(y))])
    valid=(bad==0)|(clocks[:,None]<bad)
    if np.any(y[1:][~valid]):
        raise ArithmeticError("nonzero output on a failed member")
    outputs=[]
    for field,alive in zip(y[1:],valid,strict=True):
        sp,st,v=summarize_native(field,alive,full)
        outputs.append((sp,st,v))
    s,q,v=map(np.stack,zip(*outputs))
    if not np.isfinite(s[valid]).all() or not np.isfinite(q[valid]).all():
        raise ArithmeticError("invalid surviving member")
    ratio=q[:,:,:2]/base[None,:,:2]
    over=valid&np.any((ratio>100.)|(ratio<=0),axis=-1)
    # Retain unedited data. Over-budget rows are censored at scoring, even if the
    # remaining native steps still produce finite fields.
    data=dict(shells=s,moments=q,checks=v,alive=valid,monitor=o,over=over)
    if raw is not None:
        data["li"]=raw
    return data


def snapshot(c,engines,cache,b,t,times):
    state={}
    for k,e in engines.items():
        if k=="li":
            state[k]=e.dump(cache/f"li-{b//4%2}.npz")
        else:
            state[k]=save_state(e.current(t),cache,k,b)
    # Per-trajectory peaks can legitimately be infinite on a failed LI member.
    # These live in binary state, not in JSON, and the next block refreshes them.
    publish(cache/"resume.json",dict(b=b,t=t,states=state,times=times))


def resume_at(c,engines,cache):
    data=json.loads((cache/"resume.json").read_text())
    b,t=data["b"],data["t"]
    if b%4 or c.blocks()[b][0]!=t or len(data["times"])!=b*len(engines):
        raise ValueError("invalid checkpoint interval")
    for row in data["times"]:
        if digest(cache/f"{row['tag']}-{row['block']:03d}.npz")!=row["reduced"]:
            raise ValueError("inconsistent checkpoint observation")
    for k,e in engines.items():
        sha=data["states"][k]
        if k=="li":
            e.restore(cache/f"li-{b//4%2}.npz",sha,t)
        else:
            a=e.current(t)
            restore(a,cache,k,SimpleNamespace(block=1),b,sha)
            a.frames=e.frames=t
            after_recovery(e,t)
    return b,data["times"]


def solve(c,work,inputs,out,cache,resume):
    start=perf_counter()
    if (out/"complete.json").exists():
        if resume:
            print(c.name,"already sealed")
            return
        raise FileExistsError(out)
    for q in (out,cache):
        q.mkdir(exist_ok=True,parents=True)
    if precision()!=c.bits:
        raise ValueError("set JAX_ENABLE_X64 for this group")
    jobs,cfg=required(c)
    source=inputs if c.split=="train" else work/"kf"
    w,ids,sha=load_input(source,c)
    host=device_info()
    host["precision"]=dict(li=f"float{c.bits}",spectral="float64")
    common_info=dict(config=cfg,input=array_id(w),ids=ids,source=sha,code=stamp(c),
           step_duration=H,hardware=host,seed=SEED,li_sha256=weights.SHA)
    path=out/"run.json"
    fresh=not path.exists()
    if fresh:
        if any(cache.iterdir()):
            raise FileExistsError(cache)
    else:
        if not resume:
            raise FileExistsError(out)
        previous=json.loads(path.read_text())
        if any(previous[k]!=v for k,v in common_info.items()):
            raise ValueError("different inputs, code, or hardware")
    prep=perf_counter()-start
    compile_s=compile_plan([j for tag,j in jobs.items() if tag!="li"])
    engines={}
    setup=[]
    for tag,j in jobs.items():
        if tag=="li":
            e=Inference(work,c.count,[n for _,n in c.blocks()])
        else:
            e=Executor(j,c.n,c.count)
        engines[tag]=e
        setup.append(dict(tag=tag,k=j.k,pulse=j.pulse,steps=j.steps(c.horizon),
                     fft_units=j.work(c.n,c.horizon)*c.count,setup_s=e.setup["setup_s"],
                     compile_s=e.setup.get("compile_s"),buffer_bytes=e.setup.get("buffer_bytes")))
    if fresh:
        publish(path,dict(**common_info,prepare_s=prep,spectral_compile_s=compile_s,
                          li=engines["li"].info,weights=engines["li"].manifest))
    if (cache/"resume.json").exists():
        if not (out/"setup.csv").is_file():
            raise ArithmeticError("missing timing receipt")
        done,times=resume_at(c,engines,cache)
    else:
        done,times=0,[]
    save(out/("setup.csv" if not (out/"setup.csv").exists() else f"resume-{done}.csv"),setup)
    last={r["tag"]:r["last"] for r in times}
    full=FullGrid(c.n,c.cells)
    _,base,_=summarize_native(w,np.ones(c.count,bool),full)
    print(c.name,"starting block",done,host["device"],flush=True)
    for b,(t,n) in enumerate(c.blocks()):
        if b<done:
            continue
        outputs={}
        for tag in order(c,jobs,b):
            e=engines[tag]
            raw=w if not b else None
            if tag=="li":
                outputs[tag]=neural(e,raw,t,n)
            else:
                outputs[tag]=(*e.block(raw,t,n),None)
        if array_id(w)!=common_info["input"]:
            raise ArithmeticError("input mutation")
        tracks=[]
        for slot,(tag,(y,o,timer,r)) in enumerate(outputs.items()):
            j=jobs[tag]
            if b and last[tag]!=array_id(y[0]) or not b and (
                    np.linalg.norm(w-y[0])>1.e-14*np.linalg.norm(w)):
                raise ArithmeticError((tag,t,"state no longer continuous"))
            for rec,v in zip(ids,o,strict=True):
                status=monitor(j,v,t+n)
                tracks.append(dict(tag=tag,**rec,**status,**audit_status(tag,v)))
            data=summarize(c,j,t,y,o,base,full,r)
            ix=save_fields(cache,b,j,y,data)
            last[tag]=ix["last"]
            check=data["checks"].max(axis=0)
            times.append(dict(tag=tag,block=b,slot=slot,start=t,frames=n,batch=c.count,
                    k=j.rate(t),dt=weights.DT if tag=="li" else H/j.rate(t),steps_done=j.steps(t+n),
                    failed=int(np.count_nonzero(o[:,5])),projects=int(o[:,7].sum()),
                    exceedances=int(data["over"].sum()),**timer,
                    fft_units=j.charge(c.n,t,n)*c.count,
                    full_charge=conservative(j,c.n,t,n)*c.count,
                    spectrum_check=check[0],moments_check=check[1],
                    peak_sample=check[2],hermitian=check[3],**ix))
        save(out/"times.csv",times)
        save(out/"tracks.csv",tracks)
        print(c.name,t+n,"of",c.horizon,"s",round(sum(r["wall_s"] for r in times),2),
              "LI",round(sum(r["wall_s"] for r in times if r["tag"]=="li"),2),
              "failed",sum(bool(x["failed_step"]) for x in tracks),
              "over",sum(v["exceedances"] for v in times),flush=True)
        if (b+1)%4==0 and t+n<c.horizon:
            snapshot(c,engines,cache,b+1,t+n,times)
    for e in engines.values():
        e.close()
    names=[out/f for f in ("times.csv","tracks.csv","setup.csv","run.json")]
    names.extend(sorted(out.glob("resume-*.csv")))
    publish(out/"complete.json",dict(data={q.name:digest(q) for q in names},resumed=not fresh,
                                     elapsed_s=perf_counter()-start))
    cp.get_default_memory_pool().free_all_blocks()
    print(c.name,"sealed",flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--cases",choices=CASES,nargs="+",required=True)
    for k in ("work","out","cache","inputs"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    for key in args.cases:
        solve(CASES[key],args.work,args.inputs,args.out/key,args.cache/key,args.resume)
