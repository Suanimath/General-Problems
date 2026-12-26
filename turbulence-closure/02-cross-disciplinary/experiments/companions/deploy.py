"""One chronological 50-member batch per model. No paths to observation fields."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import json
import numpy as np
import sys
from field import (PINS,C,DT,H,SEED,required,inputs,pins,physical,engines,digest,array_id,
                   order,common,conservative,extra,actual,paired50)
sys.path.insert(0,str(paired50.MATCH))
from backend import (after_recovery,save_state,restore,publish,device_info,cp)
sys.path.insert(0,str(paired50.MATCH))
from run import summarize
from native import Native
from competition import summarize_native,FullGrid,save_fields
from march import monitor,sources


def snapshot(cache,models,b,t,times):
    states={}
    for tag,e in models.items():
        if tag in PINS:
            states[tag]=e.dump(cache/f"{tag}-{b//4%2}.npz")
        else:
            states[tag]=save_state(e.current(t),cache,tag,b)
    publish(cache/"resume.json",dict(b=b,t=t,states=states,times=times))


def resume_at(cache,models):
    r=json.loads((cache/"resume.json").read_text())
    b,t=r["b"],r["t"]
    if b%4 or C.blocks()[b][0]!=t or len(r["times"])!=b*len(models):
        raise ValueError("bad snapshot schedule")
    for q in r["times"]:
        if digest(cache/f"{q['tag']}-{q['block']:03d}.npz")!=q["reduced"]:
            raise ValueError("changed observations")
    for tag,e in models.items():
        h=r["states"][tag]
        if tag in PINS:
            e.restore(cache/f"{tag}-{b//4%2}.npz",h,t)
        else:
            a=e.current(t)
            restore(a,cache,tag,SimpleNamespace(block=1),b,h)
            a.frames=e.frames=t
            after_recovery(e,t)
    return b,r["times"]


def setup(work,jobs):
    factory,compile_plan=engines()
    seconds=compile_plan([j for k,j in jobs.items() if k not in PINS])
    models={}
    records=[]
    with physical():
        for k,j in jobs.items():
            e=(Native(k,work,C.count,[n for _,n in C.blocks()])
                 if k in PINS else factory(j,C.n,C.count))
            models[k]=e
            records.append(dict(tag=k,k=j.k,pulse=j.pulse,steps=j.steps(C.horizon),
                  fft_units=j.work(C.n,C.horizon)*C.count,setup_s=e.setup["setup_s"],
                  compile_s=e.setup.get("compile_s"),buffer_bytes=e.setup.get("buffer_bytes")))
            print("initialized",k,e.setup["setup_s"],flush=True)
    return models,records,seconds


def observe(b,j,x,aux,timer,features,previous,cache,w,ids,base,full,slot,before):
    t,n=C.blocks()[b]
    if (b and previous[j.tag]!=array_id(x[0]) or
            not b and np.linalg.norm(x[0]-w)>1.e-14*np.linalg.norm(w)):
        raise ArithmeticError((b,j.tag,"changed state"))
    tracks=[dict(tag=j.tag,**rec,**monitor(j,v,t+n),**extra(j.tag,v))
                  for rec,v in zip(ids,aux,strict=True)]
    data=summarize(C,j,t,x,aux,base,full,None)
    data.update(features)
    check=data["checks"].max(axis=0)
    ix=save_fields(cache,b,j,x,data)
    previous[j.tag]=ix["last"]
    count=int(aux[0,15]) if j.tag in PINS else 0
    if j.tag in PINS and not np.all(aux[:,15]==count):
        raise ArithmeticError("mismatched timing counters")
    report=dict(tag=j.tag,block=b,slot=slot,start=t,frames=n,batch=C.count,k=j.rate(t),
            dt=DT if j.tag in PINS else H/j.rate(t),steps_done=j.steps(t+n),
            failed=int(np.count_nonzero(aux[:,5])),projects=int(aux[:,7].sum()),
            exceedances=int(data["over"].sum()),**timer,fft_units=j.charge(C.n,t,n)*C.count,
            extra_batches=count,measured_fft=actual(j,t,n,count-before),
            full_charge=conservative(j,C.n,t,n)*C.count,spectrum_check=check[0],
            moments_check=check[1],peak_sample=check[2],hermitian=check[3],**ix)
    return tracks,report


def run(work,folder,out,cache,resume):
    mark=perf_counter()
    out,cache=out/C.name,cache/C.name
    if (out/"complete.json").exists():
        if resume:
            return
        raise FileExistsError(out)
    for d in (out,cache):
        d.mkdir(exist_ok=True,parents=True)
    jobs,cfg=required()
    w,ids,sha=inputs(folder,C)
    host=device_info()
    host["precision"]=dict(lc="float32",epd="float32",spectral="float64")
    stamp=pins()
    stamp.update({"../transport/"+k:v for k,v in sources(common.KEYS["whole"]).items()})
    info=dict(config=cfg,input=array_id(w),ids=ids,source=sha,code=stamp,step_duration=H,
              hardware=host,seed=SEED)
    header=out/"run.json"
    fresh=not header.exists()
    if fresh:
        if any(cache.iterdir()):
            raise FileExistsError(cache)
    else:
        if not resume:
            raise FileExistsError(header)
        old=json.loads(header.read_text())
        if any(old[k]!=v for k,v in info.items()):
            raise ValueError("changed inputs, hardware or code")
    prep=perf_counter()-mark
    models,first,seconds=setup(work,jobs)
    if fresh:
        publish(header,dict(**info,prepare_s=prep,spectral_compile_s=seconds,
            networks={k:models[k].info for k in PINS},weights={k:models[k].manifest for k in PINS}))
    if (cache/"resume.json").exists():
        if not (out/"setup.csv").is_file():
            raise ValueError("incomplete original setup")
        done,times=resume_at(cache,models)
    else:
        done,times=0,[]
    common.save(out/("setup.csv" if not (out/"setup.csv").exists() else f"resume-{done}.csv"),first)
    previous={r["tag"]:r["last"] for r in times}
    counters={r["tag"]:int(r["extra_batches"]) for r in times}
    full=FullGrid(C.n,C.cells)
    _,base,_=summarize_native(w,np.ones(C.count,bool),full)
    print("begin",done,host["device"],flush=True)
    for b,(t,n) in enumerate(C.blocks()):
        if b<done:
            continue
        outputs={}
        with physical():
            for tag in order(jobs,b):
                args=(w if not b else None,t,n)
                y=models[tag].block(*args)
                outputs[tag]=y if tag in PINS else (*y,{})
        if array_id(w)!=info["input"]:
            raise ArithmeticError("input mutation")
        tracks=[]
        for slot,(tag,data) in enumerate(outputs.items()):
            current,timing=observe(b,jobs[tag],*data,previous,cache,w,ids,base,full,slot,counters.get(tag,0))
            counters[tag]=timing["extra_batches"]
            tracks.extend(current)
            times.append(timing)
        common.save(out/"times.csv",times)
        common.save(out/"tracks.csv",tracks)
        costs={k:round(sum(r["wall_s"] for r in times if r["tag"]==k),3) for k in (*PINS,"ladder")}
        print("companions",t+n,C.horizon,costs,"failed",sum(bool(x["failed_step"]) for x in tracks),
              "observations above limit",sum(v["exceedances"] for v in times),flush=True)
        if (b+1)%4==0 and t+n<C.horizon:
            snapshot(cache,models,b+1,t+n,times)
    for e in models.values():
        e.close()
    paths=[out/f for f in ("run.json","times.csv","tracks.csv","setup.csv")]
    paths.extend(sorted(out.glob("resume-*.csv")))
    publish(out/"complete.json",dict(data={f.name:digest(f) for f in paths},
              resumed=not fresh,elapsed_s=perf_counter()-mark))
    cp.get_default_memory_pool().free_all_blocks()
    print(C.name,"sealed",flush=True)


if __name__=="__main__":
    opt=ArgumentParser(description=__doc__)
    for k in ("work","folder","out","cache"):
        opt.add_argument("--"+k,type=Path,required=True)
    opt.add_argument("--resume",action="store_true")
    run(**vars(opt.parse_args()))
