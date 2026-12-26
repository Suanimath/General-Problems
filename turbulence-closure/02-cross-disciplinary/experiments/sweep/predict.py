"""Blind GPU run with recoverable block checkpoints. Never load a future state."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
from time import perf_counter
import numpy as np
from competition import (SEED,window,order,lock,trials,raw_source,initial,status,summarize_native,
                         block_summary,save_fields,LOCAL,CLIMATE,FullGrid,array_id,digest,H)
from schedule import save
from runner import Plan,compile_all,cp
from campaign import SRC,save_state,restore,HERE
from device_io import publish,device_info


def sources(c):
    paths=(lock(c),*(LOCAL/path for path in ("DATA.md","LOCK.md","competition.py",
            "schedule.py","runner.py","step.py","operators.cu","predict.py","assess_sweep.py",
            "fetch_validation.py")),
           *(LOCAL.parent/"edge"/v for v in ("response.cu","geometry.py","contour.py","DIRECT.md")),
           *SRC,*(HERE/v for v in ("batch.py","operators.cu","device_io.py")),
           *(CLIMATE/v for v in ("metrics_long.py","solver_long.py","pilot.py","independent/spectra.py",
              "independent/ledger.py","smag/smag.py","smag/symbols.py","smag/operators.cu","smag/__init__.py")),
           *(CLIMATE.parent/"kf256"/v for v in ("run_kf.py","paired.py","metrics.py","download.py")),
           CLIMATE.parent/"public_dns"/"fields.py")
    return {os.path.relpath(p,LOCAL):digest(p) for p in paths}


def checkpoint(plans,cache,jobs,b,t,times,records):
    # save_state alternates between two generations at a multiple of four.
    states={m:save_state(plans[m].current(t),cache,m,b) for m in jobs}
    publish(cache/"resume.json",dict(b=b,t=t,times=times,records=records,states=states))


def recover(plans,cache,jobs,c):
    from types import SimpleNamespace
    index=json.loads((cache/"resume.json").read_text())
    b,t=index["b"],index["t"]
    if c.blocks()[b][0]!=t or len(index["times"])!=b*len(jobs):
        raise ValueError("invalid checkpoint boundary")
    for row in index["times"]:
        path=cache/f"{row['tag']}-{row['block']:03d}.npz"
        if digest(path)!=row["reduced"]:
            raise ArithmeticError("changed checkpoint observations")
    for m,e in plans.items():
        a=e.current(t)
        restore(a,cache,m,SimpleNamespace(block=1),b,index["states"][m])
        a.frames=e.frames=t
    return b,index["times"],index["records"]


def run(root,out,cache,c,resume,compile_s):
    jobs,config=trials(c)
    if (out/"complete.json").exists():
        if resume:
            print(c.name,"sealed previously",flush=True)
            return
        raise FileExistsError(out)
    for p in (out,cache):
        p.mkdir(parents=True,exist_ok=True)
    t0=perf_counter()
    data,source=raw_source(root,c)
    start=perf_counter()
    w,ids=initial(data,c)
    prep=perf_counter()-start
    del data
    header=dict(config=config,source=source,step_duration=H,input=array_id(w),ids=ids,
                code=sources(c),hardware=device_info(),seed=SEED)
    fresh=not (out/"run.json").exists()
    if not fresh:
        if not resume:
            raise FileExistsError(out)
        recorded=json.loads((out/"run.json").read_text())
        if any(recorded[k]!=v for k,v in header.items()):
            raise ValueError("different input, hardware or code on resume")
    else:
        if any(cache.iterdir()):
            raise ValueError("use a fresh cache directory")
        publish(out/"run.json",dict(**header,prepare_s=prep,compile_s=compile_s))
    if shutil.disk_usage(cache).free < 1024**3:
        raise OSError("insufficient scratch space")
    print(c.name,"B",c.count,"methods",len(jobs),"device",header["hardware"]["device"],flush=True)
    plans={}
    setups=[]
    for name,j in jobs.items():
        e=plans[name]=Plan(j,c.n,c.count)
        setups.append(dict(tag=name,k=j.k,pulse=j.pulse,steps=j.steps(c.horizon),
                           fft_units=j.work(c.n,c.horizon)*c.count,**e.setup))
    if not fresh and (cache/"resume.json").exists():
        done,times,records=recover(plans,cache,jobs,c)
    else:
        done,times,records=0,[],[]
    save(out/(f"resume-{done}.csv" if not fresh else "setup.csv"),setups)
    previous={r["tag"]:r["last"] for r in times}
    full=FullGrid(c.n,c.cells)
    _,base,_=summarize_native(w,np.ones(c.count,bool),full)
    for b,(t,nf) in enumerate(c.blocks()):
        if b<done:
            continue
        right=t+nf
        # Keep the GPU stream of measured blocks free of validation FFTs and disk writes.
        obs={}
        for name in order(c,jobs,b):
            obs[name]=plans[name].block(None if b else w,t,nf)
        if array_id(w)!=header["input"]:
            raise ArithmeticError("mutated input")
        records=[]
        for slot,(name,(y,o,timing)) in enumerate(obs.items()):
            j=jobs[name]
            if not b:
                if np.linalg.norm(y[0]-w)>1.e-14*np.linalg.norm(w):
                    raise ValueError("not the submitted initial state")
            elif previous[name]!=array_id(y[0]):
                raise ValueError((b,name,"non-contiguous trajectory"))
            for rec,v in zip(ids,o,strict=True):
                records.append(dict(tag=name,**rec,**status(j,v,right)))
            state=block_summary(c,j,t,y,o,base,full)
            idx=save_fields(cache,b,j,y,state)
            previous[name]=idx["last"]
            checks=np.max(state["checks"],axis=0)
            times.append(dict(tag=name,block=b,slot=slot,start=t,frames=nf,k=j.rate(t),
                dt=H/j.rate(t),batch=c.count,steps_done=j.steps(right),**timing,
                fft_units=j.fft(c.n)*j.rate(t)*nf*c.count,
                failed=int((o[:,5]>0).sum()),projects=int(o[:,7].sum()),
                spectrum_check=checks[0],moments_check=checks[1],
                peak_sample=checks[2],hermitian=checks[3],**idx))
        save(out/"times.csv",times)
        save(out/"tracks.csv",records)
        print(c.name,"H",right,"of",c.horizon,"seconds",round(sum(v["wall_s"] for v in times),2),
              "failed",sum(bool(r["failed_step"]) for r in records),flush=True)
        if (b+1)%4==0 and right<c.horizon:
            checkpoint(plans,cache,jobs,b+1,right,times,records)
    for e in plans.values():
        e.close()
    files=[out/name for name in ("run.json","setup.csv","tracks.csv","times.csv")]
    files.extend(sorted(out.glob("resume-*.csv")))
    publish(out/"complete.json",dict(data={f.name:digest(f) for f in files},
              resumed=not fresh,elapsed_s=perf_counter()-t0))
    print(c.name,"sealed",flush=True)


def main(root,out,cache,keys,resume):
    compile_s=compile_all()
    for m in keys:
        run(root,out/m,cache/m,window(m),resume,compile_s)
        cp.get_default_memory_pool().free_all_blocks()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("root","out","cache"):
        p.add_argument(key,type=Path)
    p.add_argument("--keys",nargs="+",required=True)
    p.add_argument("--resume",action="store_true")
    main(**vars(p.parse_args()))
