"""Cost, provenance and integrity checks, independent of a live CUDA device."""
from dataclasses import replace
import json
import numpy as np
from contract import HERE,DT,SEED,order,read,digest
from assess_sweep import TIMERS


def conservative(j,n,t,size):
    if j.main and j.main.folded:
        j=replace(j,main=replace(j.main,folded=False),
                    early=replace(j.early,folded=False) if j.early else None)
    return j.charge(n,t,size)


def verify(out,c,jobs,config):
    info=json.loads((out/"complete.json").read_text())
    files=info["data"]
    if (not {"run.json","setup.csv","tracks.csv","times.csv"}<=files.keys()
            or any(digest(out/p)!=s for p,s in files.items())):
        raise ValueError("incomplete or altered records")
    spec=json.loads((out/"run.json").read_text())
    h=DT[c.src]
    if (spec["config"]!=config or spec["seed"]!=SEED or spec["step_duration"]!=h
           or [r["trajectory"] for r in spec["ids"]]!=list(c.ids())
           or not spec["code"] or any(digest(HERE/p)!=s for p,s in spec["code"].items())):
        raise ValueError("specification drift")
    setup,times,health=[read(out/f) for f in ("setup.csv","times.csv","tracks.csv")]
    if (len(times)!=len(jobs)*len(c.blocks()) or len(health)!=len(jobs)*c.count
            or [r["tag"] for r in setup]!=list(jobs)):
        raise ArithmeticError("incorrect entry count")
    monitors={m:[v for v in health if v["tag"]==m] for m in jobs}
    groups={m:[] for m in jobs}
    for j in jobs.values():
        for ident,r in zip(spec["ids"],monitors[j.tag],strict=True):
            if any(r[k]!=str(v) for k,v in ident.items()):
                raise ValueError("changed initial conditions")
            f,steps,events=map(int,(r["failed_step"],r["steps_done"],r["rescales"]))
            if (not 0<=f<=j.steps(c.horizon) or steps!=(f or j.steps(c.horizon))
                    or (float(r["failed_time"]) if r["failed_time"] else None)!=j.first_time(f)
                    or not 0.<=float(r["min_factor"])<=1. or not 0<=events<=steps
                    or not f and not 0.<float(r["peak"])<=1.e4):
                raise ValueError("incorrect health record")
            if j.main:
                count=int(r["requests"])
                if (not events<=count<=steps or events!=int(j.main.guard)*count
                       or not 0.<=float(r["max_correction"])<=1.):
                    raise ValueError("radial correction record")
    for b,(t,size) in enumerate(c.blocks()):
        for i,m in enumerate(order(c,jobs,b)):
            r=times[b*len(jobs)+i]
            j=jobs[m]
            done=j.steps(t+size)
            expected=dict(tag=m,block=b,slot=i,start=t,frames=size,k=j.rate(t),
                     batch=c.count,steps_done=done,failed=sum(0<int(v["failed_step"])<=done
                                                             for v in monitors[m]))
            fft=j.charge(c.n,t,size)*c.count
            high=conservative(j,c.n,t,size)*c.count
            if (any(r[k]!=str(v) for k,v in expected.items()) or float(r["dt"])!=h/j.rate(t)
               or not 0<fft<=high or not np.isclose(float(r["fft_units"]),fft,rtol=1.e-12,atol=0.)
               or not np.isclose(float(r["full_charge"]),high,rtol=1.e-12,atol=0.)
               or (b and r["first"]!=groups[m][-1]["last"])
               or (t+size==c.horizon and int(r["projects"])!=sum(
                         int(v["rescales"]) for v in monitors[m]))):
                raise ArithmeticError((b,m,"broken trajectory accounting"))
            for key,extra in (("wall_s","transfer_s"),("device_s","transfer_device_s")):
                seconds,over=float(r[key]),float(r[extra])
                if (not 0.<seconds<1.e6 or not 0.<=over<=seconds or
                     bool(over) and not t==j.pulse>0 or
                     key=="wall_s" and t==j.pulse>0 and not over):
                    raise ValueError((b,m,"unexpected timing"))
            groups[m].append(r)
    resources={}
    for j,r in zip(jobs.values(),setup,strict=True):
        m=j.tag
        v={k:sum(float(row[k]) for row in groups[m])
                    for k in (*TIMERS,"transfer_s","transfer_device_s","full_charge")}
        if (int(r["k"])!=j.k or int(r["pulse"])!=j.pulse or int(r["steps"])!=j.steps(c.horizon)
            or not np.isclose(float(r["fft_units"]),v["fft_units"],rtol=1.e-11,atol=0.)
            or not np.isclose(v["fft_units"],j.work(c.n,c.horizon)*c.count,rtol=1.e-11,atol=0.)
            or not 0.<float(r["setup_s"])<1.e4 or not int(r["buffer_bytes"])>0):
            raise ValueError("wrong plan, total work or memory")
        resources[m]=dict(tag=m,steps=j.steps(c.horizon),setup_s=float(r["setup_s"]),
               initial_buffers_MiB=int(r["buffer_bytes"])/2**20,**v,
               job_s=v["wall_s"]+float(r["setup_s"]),
               member_wall_ms_per_time=v["wall_s"]*1000/(c.horizon*h*c.count))
    return spec,monitors,resources,groups
