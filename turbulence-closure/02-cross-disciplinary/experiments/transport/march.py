"""Sealed, recoverable all-method validation and test campaigns."""
from argparse import ArgumentParser
from dataclasses import asdict,replace
from pathlib import Path
import os
import json
import shutil
from time import perf_counter
import numpy as np
from contract import HERE,SWEEP,HIGH,SEED,KEYS,DT,participants,file,order,array_id,digest,save
from access import launch_fields
from competition import FullGrid,summarize_native,status,block_summary,save_fields
from executor import compile_plan,Executor,after_recovery,cp
from predict import checkpoint,recover,sources as second_sources
from competition import window
from device_io import publish,device_info


def sources(c):
    paths=[HERE/path for path in ("contract.py","access.py","executor.py","profile_fit.py",
        "propagate.py","law.py","lowcost.cu","folded.cu","RESERVE.md","MODEL.md","FOLD.md",
        "FIXED.md","VISCOUS.md","specify.py","kf_proposals.py","march.py","release.py","tally.py","reader.py",
        "fit/layers.csv","fit/splitting.csv","fit/angular.csv","ring_fit/layers.csv",
        "device_fit.py","fit/calibration_cost.csv","fit/calibration_verification.csv",
        "fit/calibration.json","fit/forecast.csv","fit/fold_times.csv","fit/fold_summary.csv",
        "validation.csv","dev_check.py","validate_gpu.py","fold_speed.py","direct.py",
        "workload.py","fit/workload.csv")]
    paths.extend((HIGH/"plan.py",HIGH/"blocks.py",HIGH/"score_extended.py",HIGH/"score_re.py",
                  HIGH/"extended_store.py",file(c)))
    paths.extend(SWEEP/f for f in second_sources(window("pressure")))
    paths.extend([SWEEP/"validation_ranges.json",SWEEP.parent/"climate"/"diagnose.py"])
    return {os.path.relpath(p,HERE):digest(p) for p in paths}


def monitor(j,v,t):
    r=status(j,v,t)
    r.update(requests=None,max_correction=None)
    if j.main:
        if (not r["rescales"]<=v[19]<=r["steps_done"] or not 0.<=v[20]<=1. or
               j.main.guard and int(v[19])!=r["rescales"] or
               not j.main.guard and r["rescales"]):
            raise ArithmeticError("radial correction ledger")
        r["requests"]=int(v[19])
        r["max_correction"]=float(v[20])
    return r


def run(root,out,cache,c,resume):
    jobs,config=participants(c)
    if (out/"complete.json").exists():
        if resume:
            print(c.name,"already complete",flush=True)
            return
        raise FileExistsError(out)
    for p in (out,cache):
        p.mkdir(exist_ok=True,parents=True)
    start=perf_counter()
    built=compile_plan(jobs.values())
    t0=perf_counter()
    w,ids,source=launch_fields(root,c)
    prep=perf_counter()-t0
    info=dict(config=config,source=source,step_duration=DT[c.src],input=array_id(w),
              ids=ids,code=sources(c),hardware=device_info(),seed=SEED)
    fresh=not (out/"run.json").exists()
    if not fresh and (cache/"resume.json").exists() and not (out/"setup.csv").is_file():
        raise ValueError("checkpoint exists but the original timing plan is missing")
    if fresh:
        if any(cache.iterdir()):
            raise FileExistsError(cache)
        publish(out/"run.json",dict(**info,compile_s=built,prepare_s=prep))
    else:
        if not resume:
            raise FileExistsError(out)
        recorded=json.loads((out/"run.json").read_text())
        if any(recorded[k]!=v for k,v in info.items()):
            raise ValueError("different code, initial fields, hardware or setup")
    if shutil.disk_usage(cache).free<512*1024**2:
        raise OSError("disk nearly full")
    print(c.name,c.count,"tracks",len(jobs),"methods",info["hardware"]["device"],flush=True)
    plans={}
    setup=[]
    for m,j in jobs.items():
        e=plans[m]=Executor(j,c.n,c.count)
        setup.append(dict(tag=m,k=j.k,pulse=j.pulse,steps=j.steps(c.horizon),
                 fft_units=j.work(c.n,c.horizon)*c.count,**e.setup))
    if not fresh and (cache/"resume.json").exists():
        done,times,records=recover(plans,cache,jobs,c)
        for p in plans.values():
            after_recovery(p,c.blocks()[done][0])
    else:
        done,times,records=0,[],[]
    if not (out/"setup.csv").exists():
        save(out/"setup.csv",setup)
    elif not fresh:
        save(out/f"resume-{done}.csv",setup)
    previous={r["tag"]:r["last"] for r in times}
    full=FullGrid(c.n,c.cells)
    _,base,_=summarize_native(w,np.ones(c.count,bool),full)
    for b,(t,size) in enumerate(c.blocks()):
        if b<done:
            continue
        right=t+size
        obs={m:plans[m].block(None if b else w,t,size) for m in order(c,jobs,b)}
        if array_id(w)!=info["input"]:
            raise ArithmeticError("mutated input")
        records=[]
        for slot,(m,(y,o,timing)) in enumerate(obs.items()):
            j=jobs[m]
            if (b==0 and np.linalg.norm(y[0]-w)>1.e-14*np.linalg.norm(w)
                   or b and previous[m]!=array_id(y[0])):
                raise ValueError((m,t,"restart error"))
            for rec,v in zip(ids,o,strict=True):
                records.append(dict(tag=m,**rec,**monitor(j,v,right)))
            state=block_summary(c,j,t,y,o,base,full)
            idx=save_fields(cache,b,j,y,state)
            previous[m]=idx["last"]
            check=state["checks"].max(axis=0)
            conservative=j.charge(c.n,t,size)
            if j.main and j.main.folded:
                q=replace(j,main=replace(j.main,folded=False),
                          early=replace(j.early,folded=False) if j.early else None)
                conservative=q.charge(c.n,t,size)
            times.append(dict(tag=m,block=b,slot=slot,start=t,frames=size,k=j.rate(t),
                    dt=DT[c.src]/j.rate(t),batch=c.count,steps_done=j.steps(right),**timing,
                    fft_units=j.charge(c.n,t,size)*c.count,full_charge=conservative*c.count,
                    failed=int((o[:,5]>0).sum()),projects=int(o[:,7].sum()),
                    spectrum_check=check[0],moments_check=check[1],
                    peak_sample=check[2],hermitian=check[3],**idx))
        save(out/"times.csv",times)
        save(out/"tracks.csv",records)
        print(c.name,"H",right,"of",c.horizon,"seconds",round(sum(r["wall_s"] for r in times),2),
             "failed",sum(bool(r["failed_step"]) for r in records),flush=True)
        if (b+1)%4==0 and right<c.horizon:
            checkpoint(plans,cache,jobs,b+1,right,times,records)
    for plan in plans.values():
        plan.close()
    files=[out/f for f in ("run.json","times.csv","setup.csv","tracks.csv")]
    files.extend(sorted(out.glob("resume-*.csv")))
    publish(out/"complete.json",dict(data={p.name:digest(p) for p in files},
                resumed=not fresh,elapsed_s=perf_counter()-start))
    cp.get_default_memory_pool().free_all_blocks()
    print(c.name,"sealed",flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    for key in ("root","out","cache"):
        p.add_argument(key,type=Path)
    p.add_argument("--keys",nargs="+",choices=KEYS,default=list(KEYS))
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    for key in args.keys:
        run(args.root,args.out/key,args.cache/key,KEYS[key],args.resume)
