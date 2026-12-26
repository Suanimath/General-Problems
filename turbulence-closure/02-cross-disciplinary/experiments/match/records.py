"""Verify the complete time ledger before releasing any scoring inputs."""
import json
import numpy as np
from rules import (HERE,SEED,OPERATIONS,weights,H,array_id,digest,order,read,
                   physical_check,canonical)
from competition_set import pins
from release import conservative
from assess_sweep import TIMERS


def require(value,label):
    if not value:
        raise ValueError(label)


def audit_status(tag,v):
    return dict(peak_is_bound=tag=="li",max_speed_squared=v[11] if tag=="li" else None,
                roundoff=v[12] if tag=="li" else None)


def locked(c,jobs,cfg,out):
    meta=json.loads((out/"complete.json").read_text())
    require({"setup.csv","times.csv","tracks.csv","run.json"}<=set(meta["data"]),"missing files")
    for key,sha in meta["data"].items():
        require(digest(out/key)==sha,"result file differs from seal")
    header=json.loads((out/"run.json").read_text())
    require(header["config"]==cfg and header["seed"]==SEED and header["step_duration"]==H and
            all(header["code"][p]==s for p,s in pins(c).items()) and
            all(digest(HERE/k)==v for k,v in header["code"].items()),
            "changed configuration or code")
    m=header["li"]
    require((m["conv"],m["fft"],m["ifft"],m["graph_mac"],m["bits"],m["precision"],
             m["backend"],header["li_sha256"])==(7,3,3,OPERATIONS,c.bits,"highest","gpu",weights.SHA),
            "incorrect LI execution stack")
    tensor=json.loads((HERE.parent/"learned"/"tensors.json").read_text())
    require(header["weights"]==tensor,"parameter table mismatch")
    ids=header["ids"]
    require([r["trajectory"] for r in ids]==list(c.ids()),"starting frames")
    setup,times,health=[read(out/name) for name in ("setup.csv","times.csv","tracks.csv")]
    require(len(times)==len(c.blocks())*len(jobs) and len(health)==c.count*len(jobs)
            and [r["tag"] for r in setup]==list(jobs),"wrong row counts")
    rows={m:[r for r in health if r["tag"]==m] for m in jobs}
    chunks={m:[] for m in jobs}
    for m,j in jobs.items():
        for initial,r in zip(ids,rows[m],strict=True):
            require(all(r[k]==str(v) for k,v in initial.items()),"different inputs")
            f=int(r["failed_step"])
            steps=j.steps(c.horizon)
            require(0<=f<=steps and int(r["steps_done"])==(f or steps)
                    and (float(r["failed_time"]) if f else None)==j.first_time(f)
                    and 0<float(r["min_factor"])<=1 and 0<=int(r["rescales"])<=(f or steps)
                    and (f or 0.<float(r["peak"])<=1.e4),"failure counts or time")
            require(r["peak_is_bound"]==str(m=="li"),"wrong peak label")
            if m=="li" and not f:
                peak=physical_check([float(r["max_speed_squared"])],[0])[0]
                require(np.isclose(peak,float(r["peak"]),rtol=2.e-15,atol=0.)
                        and float(r["roundoff"])<=5.e-5,"coefficient bound")
            if j.main:
                calls=int(r["requests"])
                require(0<=calls<=(f or steps) and int(j.main.guard)*calls==int(r["rescales"])
                        and 0.<=float(r["max_correction"])<=1.,"projection ledger")
    for b,(t,n) in enumerate(c.blocks()):
        for slot,m in enumerate(order(c,jobs,b)):
            r=times[b*len(jobs)+slot]
            j=jobs[m]
            done=j.steps(t+n)
            expected=dict(tag=m,slot=slot,batch=c.count,block=b,start=t,frames=n,k=j.rate(t),
                    dt=weights.DT if m=="li" else H/j.rate(t),steps_done=done,
                    failed=sum(0<int(q["failed_step"])<=done for q in rows[m]))
            require(all(r[k]==str(v) for k,v in expected.items()),(m,b,"timing layout"))
            require(not b or r["first"]==chunks[m][-1]["last"],"broken state history")
            a,h=j.charge(c.n,t,n)*c.count,conservative(j,c.n,t,n)*c.count
            require(0<a<=h and a==float(r["fft_units"]) and h==float(r["full_charge"]),
                    "unexplained FFT count")
            for total,over in (("wall_s","transfer_s"),("device_s","transfer_device_s")):
                use,init=float(r[total]),float(r[over])
                require(0.<use<1.e6 and 0.<=init<=use and (not init or t==j.pulse>0)
                        and (total!="wall_s" or not t==j.pulse>0 or init>0),"timing")
            if t+n==c.horizon:
                require(int(r["projects"])==sum(int(q["rescales"]) for q in rows[m]),"guard ledger")
            chunks[m].append(r)
    prices={}
    for r in setup:
        m=r["tag"]
        j=jobs[m]
        totals={k:sum(float(x[k]) for x in chunks[m])
            for k in (*TIMERS,"transfer_s","transfer_device_s","full_charge")}
        require(float(r["k"])==j.k and int(r["steps"])==j.steps(c.horizon) and
                int(r["pulse"])==j.pulse and 0<float(r["setup_s"])<1.e5 and
                np.isclose(totals["fft_units"],j.work(c.n,c.horizon)*c.count,rtol=1.e-12)
                and float(r["fft_units"])==j.work(c.n,c.horizon)*c.count,"wrong costs")
        warm=totals["wall_s"]
        prices[m]=dict(tag=m,steps=j.steps(c.horizon),setup_s=float(r["setup_s"]),**totals,
                 job_s=warm+float(r["setup_s"]),
                 member_wall_ms_per_time=warm*1000/(c.count*c.horizon*H))
    return header,rows,prices,chunks


def health_blocks(c,j,records,chunks,cache,w):
    """Recheck LI raw-to-canonical conversion and all output envelope flags."""
    triggers=[]
    worst=0.
    last=w
    for b,r in enumerate(chunks):
        t,n=c.blocks()[b]
        p=cache/f"{j.tag}-{b:03d}.npz"
        require(digest(p)==r["reduced"],"changed reductions")
        with np.load(p,allow_pickle=False) as z:
            over=z["over"]
            require(int(over.sum())==int(r["exceedances"]),"envelope count")
            triggers.append(over)
            if j.tag=="li":
                x=z["li"]
                require(x.dtype==(np.complex64 if c.bits==32 else np.complex128)
                        and x.shape==(c.count,n,c.n,c.n//2+1),"unexpected LI precision")
                a,delta=canonical(x.swapaxes(0,1))
                worst=max(worst,delta)
                check=z["monitor"]
                physical_check(check[:,11],check[:,5])
                require(np.all(check[:,12]==delta),"unrecorded canonicalization")
                require(array_id(a[-1])==r["last"],"different final LI field")
                require(array_id(np.concatenate([last[None],a]))==r["forecast"],
                        "wrong LI output archive")
                last=a[-1]
            if b+1==len(chunks):
                for v,item in zip(z["monitor"],records,strict=True):
                    for k,s in audit_status(j.tag,v).items():
                        require(item[k]==("" if s is None else str(s)),"changed status")
    return np.concatenate(triggers),worst
