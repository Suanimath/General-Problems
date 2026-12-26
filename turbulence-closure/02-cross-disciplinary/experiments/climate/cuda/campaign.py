"""Predict one predeclared KF256 campaign. No forecast scoring or future reads."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
from batch import Batch,functions,cp,H,HERE,work
from device_io import inputs,build,diagnostics,publish,manifest
from envelope import Protected,extra
from leap import Wave,leap,work as wave_work
from dynamic import Dynamic,work as dynamic_work
from dynamic.dynamic import dynamic_functions
from ngmr import NGMR,work as ngmr_work
from ngmr.ngmr import ngmr_functions
from fields import resize
from run_kf import open_record,save,array_id,digest
from protocol import case,schedule,order,units,KEYS,SEED,COUNT

SRC=(HERE/"campaign.py",HERE/"leap.py",HERE/"leap.cu",HERE/"envelope.py",
     HERE/"envelope.cu",HERE.parent/"protocol.py",HERE.parent/"PLAN.md",
     *(HERE.parent/f"{s}/{name}" for s in ("dynamic","ngmr") for name in
       (f"{s}.py","operators.cu","__init__.py")))


def compile_modules():
    start=perf_counter()
    for load in (functions,extra,leap,dynamic_functions,ngmr_functions):
        load()
    return perf_counter()-start


def make(c,j,count):
    n=c.n+j.extra
    kw=dict(n=n,model=j.model,batch=count,k=j.k,interval=H,cells=c.cells*n/c.n)
    if j.model in ("dynamic","sdmm2"):
        factory,ops=Dynamic,dynamic_work
    elif j.model=="ngmr":
        factory,ops=NGMR,ngmr_work
    else:
        kw.update(tail=j.tail)
        factory,ops=Batch,work
        if j.mode in ("plain","radial"):
            factory=Protected
            kw.update(protect=j.mode)
        elif j.mode=="wave":
            factory,ops=Wave,wave_work
    r=(n/c.n)**2*np.log(1.5*n)/np.log(1.5*c.n)
    if not np.isclose(units(c,j),ops(j.model,n)*r*j.k,rtol=1.e-13,atol=1.e-10):
        raise ValueError("transform accounting")
    return build(create=factory,**kw)


def block(engine,w,c,j):
    # Charge padding and diagnostic restriction to the larger-grid competitors.
    extra_s=0.
    if j.extra and w is not None:
        start=perf_counter()
        w=resize(w,c.n+j.extra)
        extra_s=perf_counter()-start
    y,o,times=engine.run(w,c.block)
    if j.extra:
        start=perf_counter()
        y=resize(y,c.n)
        extra_s+=perf_counter()-start
    times.update(conversion_s=extra_s,wall_s=times["wall_s"]+extra_s)
    return y,o,times


def save_state(engine,folder,tag,b):
    # Wave checkpoints fall exactly at gate refresh boundaries.
    attrs=("w","obs","acc","stress")
    with engine.stream:
        data={k:getattr(engine,k).get() for k in attrs if hasattr(engine,k)}
    name=folder/f"{tag}-{b//4%2}.npz"
    np.savez(name,completed=b,**data)
    return digest(name)


def restore(engine,folder,tag,c,b,sha):
    name=folder/f"{tag}-{b//4%2}.npz"
    if digest(name)!=sha:
        raise ValueError("checkpoint checksum")
    with np.load(name,allow_pickle=False) as f,engine.stream:
        if int(f["completed"])!=b:
            raise ValueError("checkpoint generation")
        for k in ("w","obs","acc","stress"):
            if hasattr(engine,k):
                getattr(engine,k).set(f[k])
        engine.frames=c.block*b
        engine.stream.synchronize()


def simulate(c,w,hashes,prep,out,cache,resume=False):
    jobs=schedule(c)
    count=len(w)
    needed=(c.horizon+1)*w.nbytes*len(jobs)
    if not resume and shutil.disk_usage(cache).free<needed+2**30:
        raise OSError(f"space required {needed+2**30}")
    if (out/"complete.json").exists():
        raise FileExistsError("complete campaign")
    if resume:
        idx=json.loads((cache/"checkpoint.json").read_text())
        done=idx["done"]
        if array_id(w)!=idx["input"]:
            raise ValueError("changed checkpoint input")
        times=idx["times"]
    else:
        done=0
        times=[]
    plans={}
    matrices={}
    setups=[]
    for tag,j in jobs.items():
        engine,s=make(c,j,count)
        plans[tag]=engine
        if resume:
            restore(engine,cache,tag,c,done,idx["states"][tag])
        setups.append(dict(**asdict(j),native=c.n+j.extra,fft_units=units(c,j),**s))
        matrices[tag]=np.lib.format.open_memmap(cache/(tag+".npy"),
                      mode="r+" if resume else "w+",dtype=np.complex128,
                      shape=(c.horizon+1,*w.shape))
    save(out/("setup.csv" if not resume else f"setup-resume{done}.csv"),setups)
    start_digest=array_id(w)
    print(c.name,"B",count,"models",len(jobs),"from",done,flush=True)
    for b in range(done,c.blocks):
        left=b*c.block
        right=left+c.block
        records=[]
        for slot,tag in enumerate(order(c,b)):
            j=jobs[tag]
            y,o,timing=block(plans[tag],None if b else w,c,j)
            old=matrices[tag]
            if b and not np.array_equal(y[0],old[left]):
                raise ValueError((b,tag,"discontinuous forecast"))
            if not b:
                if np.linalg.norm(y[0]-w)>1.e-14*np.linalg.norm(w):
                    raise ValueError("wrong starting condition")
                old[0]=w
            old[left+1:right+1]=y[1:]
            times.append(dict(block=b,slot=slot,tag=tag,k=j.k,dt=H/j.k,
                     fft_units=units(c,j)*count*c.block,batch=count,
                     failed=int((o[:,5]>0).sum()),projects=int(o[:,7].sum()),**timing))
            for i,v in enumerate(o):
                rec=diagnostics(v,j.k*right)
                records.append(dict(tag=tag,trajectory=i,raw=hashes[i][0],input=hashes[i][1],
                               **rec,aux19=v[19],aux20=v[20],aux21=v[21],aux22=v[22]))
        if array_id(w)!=start_digest:
            raise ValueError("mutated input")
        save(out/"times.csv",times)
        save(out/"tracks.csv",records)
        print(c.name,"H",right,"of",c.horizon,"wall",round(sum(t["wall_s"] for t in times),2),
              "failed",sum(r["failed_step"]>0 for r in records),flush=True)
        if (b+1)%4==0 and right<c.horizon:
            for a in matrices.values():
                a.flush()
            states={tag:save_state(e,cache,tag,b+1) for tag,e in plans.items()}
            publish(cache/"checkpoint.json",dict(done=b+1,times=times,states=states,
                     input=start_digest))
    for plan in plans.values():
        plan.close()
    for a in matrices.values():
        a.flush()
    sources={name:digest(out/name) for name in ("run.json","setup.csv","times.csv","tracks.csv")}
    publish(out/"complete.json",dict(data=sources,prepare_s=prep,hashes={
             tag:digest(cache/(tag+".npy")) for tag in jobs},resumed=resume))


def main(root,out,cache,keys,resume):
    x,sha=open_record(root)
    compile_s=compile_modules()
    for name in keys:
        t0=perf_counter()
        c=case(name)
        dst=out/name
        folder=cache/name
        run=dst/"run.json"
        if resume and run.exists():
            info=json.loads(run.read_text())
            if (info["source"]!=sha or info["condition"]!=asdict(c)
                    or any(digest(HERE/p)!=d for p,d in info["code"].items())):
                raise ValueError("refuse changed source on resume")
            if (dst/"complete.json").exists():
                print(name,"already finished",flush=True)
                continue
            go=True
        else:
            info=manifest(dst,folder,sha,SRC,dict(condition=asdict(c),seed=SEED,
                                modules_s=compile_s,jobs=[asdict(j) for j in schedule(c).values()]))
            go=False
        print(name,info["machine"],flush=True)
        w,ids,s=inputs(x,range(COUNT),c.origin,c.n,c.cells)
        simulate(c,w,ids,s,dst,folder,go)
        cp.get_default_memory_pool().free_all_blocks()
        print(name,"sealed",round(perf_counter()-t0,2),"seconds",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for tag in ("root","out","cache"):
        p.add_argument(tag,type=Path)
    p.add_argument("--keys",nargs="+",choices=KEYS,default=KEYS)
    p.add_argument("--resume",action="store_true")
    main(**vars(p.parse_args()))
