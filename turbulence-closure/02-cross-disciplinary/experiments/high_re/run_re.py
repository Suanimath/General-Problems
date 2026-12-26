"""Same-precision high-Re test. All forecasts precede access to reference times."""
from argparse import ArgumentParser
from dataclasses import asdict
import json
import os
import shutil
from time import perf_counter
from pathlib import Path
import numpy as np
import h5py
from plan import (HERE,CLIM,MASTER,PAIR,settings,jobs,sequence,STEP,SIZES,
                  project,array_id,digest,save,grid,units)
from campaign import (compile_modules,build,Batch,Dynamic,NGMR,Wave,cp,
                      SRC,diagnostics,publish,save_state,restore)
from device_io import device_info,KD
from fields import ft,resize
from metrics_long import SCALARS
from extended_store import trace_values

SHA="fc4a690c1b92ab1cd8fb7d3caa48a3949ebdb3f39fd44f43670326c88f442ffe"


def starts(root,n):
    f=root/"Case1-test.mat"
    if digest(f)!=SHA:
        raise ValueError("Case 1 checksum")
    with h5py.File(f,"r") as h:
        raw=h["Omega"][:]
    if raw.shape!=(1024,1024,20) or raw.dtype!=np.float64:
        raise ValueError("wrong data layout")
    fields=[]
    ids=[]
    for i in range(20):
        w=np.ascontiguousarray(raw[:,:,i].T)
        a=resize(ft(w),1024)
        a[0,0]=0.
        old=json.loads((MASTER/f"frame_{i:02d}"/"input.json").read_text())
        if (array_id(w)!=old["info"]["raw_sha256"] or array_id(a)!=old["info"]["spectrum_sha256"]
                or array_id(project(a,128))!=old["w0_id"]):
            raise ArithmeticError("initial state mismatch")
        v=project(a,n)
        fields.append(v)
        ids.append((array_id(w),array_id(v)))
    return np.stack(fields),ids


def engine(c,j,batch,k=None):
    params=dict(n=c.n,model=j.model,batch=batch,k=j.k if k is None else k,
                interval=STEP if k is None else k*STEP/j.k,cells=2.,
                nu=1./20000,axis=0)
    if j.mode=="wave":
        return build(create=Wave,**params)
    if j.model in ("sdmm2","dynamic"):
        return build(create=Dynamic,**params)
    if j.model=="ngmr":
        return build(create=NGMR,**params)
    return build(tail=j.tail,**params)


def manifest(c):
    source=(HERE/"plan.py",HERE/"PLAN.md",HERE/"run_re.py",CLIM/"solver_long.py",
            HERE/"EXPANSION.md",HERE/"extended_store.py",
            CLIM/"independent/spectra.py",CLIM/"independent/ledger.py",
            CLIM/"metrics_long.py",CLIM/"cuda/batch.py",CLIM/"cuda/operators.cu",
            CLIM/"cuda/device_io.py",KD/"run_kf.py",KD/"../public_dns/fields.py",*SRC)
    return dict(source=SHA,api="Zenodo 17173020",file="Case1-test.mat",interval=STEP,
                condition=asdict(c),jobs=[asdict(j) for j in jobs(c).values()],paired=list(PAIR),
                machine=device_info(),code={os.path.relpath(p,HERE):digest(p) for p in source})


def prepare(c,root,out,cache,resume,compile_s):
    meta=manifest(c)
    path=out/"run.json"
    for f in (out,cache):
        f.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if not resume:
            raise FileExistsError(path)
        old=json.loads(path.read_text())
        if any(old[k]!=v for k,v in meta.items()):
            raise ValueError("incompatible run identity")
        if (out/"complete.json").exists():
            print(c.name,"already sealed",flush=True)
            return
    else:
        need=(c.horizon+1)*len(PAIR)*c.n*(1+c.n//2)*16*len(jobs(c))
        need+=((c.horizon+1)*20*2*(round(c.n/np.sqrt(2))+1)*8+
               20*c.n*(1+c.n//2)*16)*len(jobs(c))
        if shutil.disk_usage(cache).free<need+2**30:
            raise OSError("insufficient space")
        publish(path,dict(**meta,modules_s=compile_s))
        resume=False
    t=perf_counter()
    w,ids=starts(root,c.n)
    prep=perf_counter()-t
    simulate(c,w,ids,out,cache,resume,prep)


def simulate(c,w,ids,out,cache,resume,prep):
    start=array_id(w)
    plans=jobs(c)
    count=len(w)
    if resume:
        idx=json.loads((cache/"checkpoint.json").read_text())
        b0=idx["done"]
        if idx["input"]!=start:
            raise ValueError("different starting fields")
        times=idx["times"]
        previous=idx["end"]
    else:
        b0=0
        times=[]
        previous={}
    gpu={}
    setup=[]
    fields={}
    traces={}
    shells={}
    for tag,j in plans.items():
        g,s=engine(c,j,count)
        gpu[tag]=g
        if resume:
            restore(g,cache,tag,c,b0,idx["states"][tag])
        setup.append(dict(**asdict(j),native=c.n,fft_units=units(c,j),**s))
        mode="r+" if resume else "w+"
        fields[tag]=np.lib.format.open_memmap(cache/(tag+".npy"),mode=mode,dtype=np.complex128,
                                shape=(c.horizon+1,len(PAIR),*w.shape[1:]))
        traces[tag]=np.lib.format.open_memmap(cache/(tag+"-qa.npy"),mode=mode,dtype=np.float64,
                                shape=(c.horizon+1,count,len(SCALARS)))
        shells[tag]=np.lib.format.open_memmap(cache/(tag+"-shells.npy"),mode=mode,dtype=np.float64,
                                shape=(c.horizon+1,count,2,round(c.n/np.sqrt(2))+1))
    save(out/(f"setup-resume{b0}.csv" if resume else "setup.csv"),setup)
    print(c.name,count,"members",len(gpu),"models from",b0,flush=True)
    for b in range(b0,c.blocks):
        left=b*c.block
        right=left+c.block
        tracks=[]
        for slot,tag in enumerate(sequence(c,b)):
            j=plans[tag]
            y,o,r=gpu[tag].run(None if b else w,c.block)
            if not b:
                if np.linalg.norm(y[0]-w)>1.e-14*np.linalg.norm(w):
                    raise ArithmeticError("initial-state difference")
                fields[tag][0]=w[list(PAIR)]
                np.save(cache/(tag+"-first.npy"),y[1],allow_pickle=False)
            elif (array_id(y[0])!=previous[tag] or
                  not np.array_equal(y[0,list(PAIR)],fields[tag][left])):
                raise ArithmeticError((tag,b,"discontinuity"))
            previous[tag]=array_id(y[-1])
            fields[tag][left+1:right+1]=y[1:,list(PAIR)]
            audit=trace_values(traces[tag],y,o,j,left,shells[tag])
            times.append(dict(block=b,slot=slot,tag=tag,k=j.k,dt=STEP/j.k,
                    fft_units=units(c,j)*count*c.block,batch=count,
                    failed=int((o[:,5]>0).sum()),projects=int(o[:,7].sum()),
                    final_state=previous[tag],block_sha256=array_id(y),**audit,**r))
            for i,v in enumerate(o):
                rec=diagnostics(v,j.k*right)
                tracks.append(dict(tag=tag,trajectory=i,raw=ids[i][0],input=ids[i][1],
                        **rec,aux19=v[19],aux20=v[20],aux21=v[21],aux22=v[22]))
        if array_id(w)!=start:
            raise ArithmeticError("changed initial field")
        save(out/"times.csv",times)
        save(out/"tracks.csv",tracks)
        print(c.name,"time",right*STEP,"wall",round(sum(t["wall_s"] for t in times),2),
              "failed",sum(r["failed_step"]>0 for r in tracks),flush=True)
        if (b+1)%4==0 and right<c.horizon:
            for a in (*fields.values(),*traces.values(),*shells.values()):
                a.flush()
            states={m:save_state(g,cache,m,b+1) for m,g in gpu.items()}
            publish(cache/"checkpoint.json",dict(done=b+1,input=start,times=times,
                                                end=previous,states=states))
    for g in gpu.values():
        g.close()
    for a in (*fields.values(),*traces.values(),*shells.values()):
        a.flush()
    np.savez_compressed(out/"diagnostics.npz",**traces)
    keys=("setup.csv","run.json","tracks.csv","times.csv","diagnostics.npz")
    supplemental={m+"-"+name+".npy":digest(cache/(m+"-"+name+".npy"))
                  for m in plans for name in ("shells","first")}
    publish(out/"complete.json",dict(data={k:digest(out/k) for k in keys},prepare_s=prep,
            supplemental=supplemental,
            hashes={m:digest(cache/(m+".npy")) for m in plans},resumed=resume))


def main(root,out,cache,sizes,resume):
    print(device_info(),flush=True)
    init=compile_modules()
    for n in sizes:
        prepare(settings(n),root,out/str(n),cache/str(n),resume,init)
        cp.get_default_memory_pool().free_all_blocks()
        print(n,"sealed",flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    for key in ("root","out","cache"):
        p.add_argument(key,type=Path)
    p.add_argument("--sizes",nargs="+",type=int,choices=SIZES,default=SIZES)
    p.add_argument("--resume",action="store_true")
    main(**vars(p.parse_args()))
