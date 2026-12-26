"""Audit elapsed costs, stored network observations and acceptance before ranking."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
import numpy as np
from field import (PINS,C,H,DT,SEED,HERE,BASE,paired50,common,records,order,conservative,
                   extra,actual,rules,blind,inputs,bind,run_tail,grade,step_count,pins,required,
                   digest,array_id,LAYERS,conv_macs)
from reporting import checked_canonical
from records import require
from assess_sweep import TIMERS
from tally import decision,frontier,compare_kf


def ledger(out,jobs,cfg):
    receipt=json.loads((out/"complete.json").read_text())
    fs=receipt["data"]
    require({"run.json","setup.csv","times.csv","tracks.csv"}<=fs.keys()
            and all(digest(out/p)==h for p,h in fs.items()),"broken prediction seal")
    header=json.loads((out/"run.json").read_text())
    require(header["config"]==cfg and header["seed"]==SEED and header["step_duration"]==H
            and all(header["code"][p]==h for p,h in pins().items())
            and all(digest(paired50.MATCH/p)==h for p,h in header["code"].items()),
            "altered implementation")
    weights=json.loads((HERE/"manifest.json").read_text())
    for k in PINS:
        m=header["networks"][k]
        ft=3 if k=="lc" else 0
        require((m["conv"],m["fft"],m["ifft"],m["graph_mac"],m["bits"],m["precision"],
                 m["backend"])==(LAYERS[k],ft,ft,conv_macs(k),32,"highest","gpu")
                 and header["weights"][k]==weights[k]["params"],"wrong parameter structure")
    ids=header["ids"]
    require([v["trajectory"] for v in ids]==list(C.ids()),"trajectory IDs")
    setup,times,tracks=[common.read(out/p) for p in ("setup.csv","times.csv","tracks.csv")]
    require([r["tag"] for r in setup]==list(jobs) and len(times)==len(C.blocks())*len(jobs)
            and len(tracks)==C.count*len(jobs),"row count")
    rows={k:[r for r in tracks if r["tag"]==k] for k in jobs}
    clocks={k:[] for k in jobs}
    for k,j in jobs.items():
        for source,r in zip(ids,rows[k],strict=True):
            require(all(r[name]==str(v) for name,v in source.items()),"inconsistent trajectory")
            f=int(r["failed_step"])
            require(0<=f<=j.steps(C.horizon) and int(r["steps_done"])==(f or j.steps(C.horizon))
                    and (float(r["failed_time"]) if f else None)==j.first_time(f)
                    and 0<float(r["min_factor"])<=1 and (f or 0<float(r["peak"])<=1.e4)
                    and r["peak_is_bound"]==str(k in PINS),"termination")
            if k in PINS:
                require(0<=int(r["checked_steps"])<=int(r["steps_done"]) and
                        0<=int(r["nonfinite"])<=int(bool(f)),"spectral bound")
                if not f and not int(r["checked_steps"]):
                    require(np.isclose(14*np.sqrt(float(r["max_speed_squared"])),
                                       float(r["peak"]),rtol=3.e-6,atol=1.e-8),
                            "invalid Parseval bound")
            elif j.main:
                require(0<=int(r["requests"])<=int(r["steps_done"])
                   and int(r["rescales"])==int(j.main.guard)*int(r["requests"])
                   and 0.<=float(r["max_correction"])<=1.,"intervention ledger")
    for b,(t,n) in enumerate(C.blocks()):
        for slot,k in enumerate(order(jobs,b)):
            j=jobs[k]
            r=times[b*len(jobs)+slot]
            done=j.steps(t+n)
            count=int(r["extra_batches"])
            before=int(clocks[k][-1]["extra_batches"]) if b else 0
            if t+n==C.horizon:
                require(all(int(v["extra_batches"])==count for v in rows[k]),"final checks")
            expect=dict(tag=k,slot=slot,batch=C.count,block=b,start=t,frames=n,k=j.rate(t),
                   measured_fft=actual(j,t,n,count-before),
                   dt=DT if k in PINS else H/j.rate(t),steps_done=done,
                   failed=sum(0<int(v["failed_step"])<=done for v in rows[k]),
                   fft_units=j.charge(C.n,t,n)*C.count,full_charge=conservative(j,C.n,t,n)*C.count)
            require(all(str(v)==r[name] for name,v in expect.items()),(b,k,"timing"))
            require(not b or clocks[k][-1]["last"]==r["first"],"history lost")
            require(0<float(r["fft_units"])<=float(r["full_charge"]),"invalid cost")
            for measured,extra_time in (("wall_s","transfer_s"),("device_s","transfer_device_s")):
                d,s=float(r[measured]),float(r[extra_time])
                require(0<d<1.e6 and 0<=s<=d and (not s or t==j.pulse>0)
                   and (measured!="wall_s" or not t==j.pulse>0 or s>0),"timing or transfer")
            if t+n==C.horizon:
                require(int(r["projects"])==sum(int(q["rescales"]) for q in rows[k]),"projections")
            clocks[k].append(r)
    prices={}
    for v in setup:
        k=v["tag"]
        j=jobs[k]
        totals={p:sum(float(r[p]) for r in clocks[k])
                for p in (*TIMERS,"transfer_s","transfer_device_s","full_charge")}
        seconds=totals["wall_s"]
        require(float(v["k"])==j.k and int(v["pulse"])==j.pulse and
                int(v["steps"])==j.steps(C.horizon) and 0<float(v["setup_s"])<1.e6
                and float(v["fft_units"])==j.work(C.n,C.horizon)*C.count and
                np.isclose(totals["fft_units"],float(v["fft_units"]),rtol=1.e-12),"setup")
        prices[k]=dict(tag=k,steps=j.steps(C.horizon),setup_s=float(v["setup_s"]),**totals,
               job_s=float(v["setup_s"])+seconds,
               member_wall_ms_per_time=seconds*1000/(C.count*C.horizon*H))
    return header,rows,prices,clocks


def audit_blocks(c,j,rows,blocks,cache,init,details):
    if j.tag not in PINS:
        return records.health_blocks(c,j,rows,blocks,cache,init)
    traces=[]
    valid=[]
    over=[]
    last=init
    worst=0.
    checks=0
    previous_count=0
    for b,r in enumerate(blocks):
        t,n=C.blocks()[b]
        p=cache/f"{j.tag}-{b:03d}.npz"
        require(digest(p)==r["reduced"],"modified native output")
        with np.load(p,allow_pickle=False) as data:
            x=data["raw"]
            require(x.shape==(C.count,n,C.n,C.n//2+1) and x.dtype=="<c8","native output")
            a,delta=checked_canonical(x.swapaxes(0,1))
            worst=max(delta,worst)
            require(array_id(last)==r["first"] and array_id(a[-1])==r["last"] and
              array_id(np.concatenate([last[None],a]))==r["forecast"],"network field")
            last=a[-1]
            q=data["trace"]
            mon=data["monitor"]
            mask=data["alive"]
            require(np.all(mon[:,12]==delta) and np.all(mon[:,13]>=checks)
               and q.shape==(n,C.count,4) and np.isfinite(q).all() and
               np.all((q[...,0]>=0)&(q[...,0]<=1.0001))
               and np.all(q[...,1]>=0) and np.all(q[...,2]**2+q[...,3]**2<=q[...,1]*1.0001+1.e-10)
               and not np.any(q[~mask]) and not np.any(a[~mask]),"velocity diagnostic")
            count=int(r["extra_batches"])
            change=mon[:,13]-checks
            require(np.all(mon[:,15]==count) and change.max()<=count-previous_count<=change.sum(),
                    "conditional FFT ledger")
            previous_count=count
            checks=mon[:,13]
            require(int(r["exceedances"])==int(data["over"].sum()),"envelope flags")
            if b==len(blocks)-1:
                for row,v in zip(rows,mon,strict=True):
                    require(all(row[k]==("" if val is None else str(val))
                                for k,val in extra(j.tag,v).items()),"final check")
            traces.append(q)
            valid.append(mask)
            over.append(data["over"])
    z,ok,ob=map(np.concatenate,(traces,valid,over))
    valid=ok & ~np.maximum.accumulate(ob,axis=0)
    for i in C.ids():
        # Trace index 0 is the first positive observation. For full survivors
        # we use the same burn-in as the main spectral loss.
        mask=valid[:,i].copy()
        mask[:C.burn-1]=False
        q=z[mask,i]
        d=dict(tag=j.tag,trajectory=i,success=bool(valid[-1,i]),count=len(q),
               div_mean=None,div_peak=None,mean_speed2=None,mean_mode_rms=None)
        if len(q):
            d.update(div_mean=float(q[:,0].mean()),div_peak=float(q[:,0].max()),
                     mean_speed2=float(q[:,1].mean()),
                     mean_mode_rms=float(np.sqrt((q[:,2:]**2).sum(axis=1).mean())))
        details.append(d)
    return ob,worst


def judge(dst,jobs,cfg,rows,prices,clocks):
    path=dst/"statistics.npz"
    require(digest(path)==(dst/"statistics.sha256").read_text().split()[0],"score archive")
    require(digest(dst/"velocity.csv")== (dst/"velocity.sha256").read_text().split()[0],
            "velocity ledger")
    with np.load(path,allow_pickle=False) as data:
        eff={k:grade.stricter(C,j,rows[k],data[k+"_first_over"]) for k,j in jobs.items()}
        common.save(dst/"effective.csv",[r for k in jobs for r in eff[k]])
        scores,fail=grade.summarize(C,dst,jobs,eff,prices)
        compare_kf(dst,C,jobs,cfg,prices,clocks,scores,fail)
        grade.second_grid(C,dst,data,fail)
    main=cfg["primary"]
    output=[]
    for name in jobs:
        if name==main:
            continue
        r=decision(C,main,name,prices,scores,fail)
        mark=name in PINS
        r.update(registered=mark,under_wall_and_device=max(r["wall_s_ratio"],r["device_s_ratio"])<=1.,
            meets_joint=bool(mark and r["within"] and not r["candidate_failed"]
                 and r["base_failed"]>0 and r["exact_two_sided"]<.025 and
                 r["common"] and r["low975"]>0.))
        output.append(r)
    common.save(dst/"decision.csv",output)
    frontier(C,dst,jobs,scores,prices,fail)
    sys.path.insert(0,str(BASE/"halo"))
    import run_memory
    with bind(run_memory,calibration=run_tail.calibration):
        run_memory.amortize(C,dst,jobs,dict(detail=[k for k in jobs if k not in PINS]),prices)
    native=[]
    for key in PINS:
        v=[r for r in common.read(dst/"velocity.csv") if r["tag"]==key]
        ok=[r for r in v if r["success"]=="True"]
        require([int(r["trajectory"]) for r in v]==list(C.ids()) and
              all((r["success"]=="True")==bool(~fail[key][i]) for i,r in enumerate(v)),
              "different velocity survivors")
        native.append(dict(tag=key,mac=conv_macs(key)*step_count(C.horizon)*C.count,
            extra_batches=int(clocks[key][-1]["extra_batches"]),
            measured_fft=sum(float(t["measured_fft"]) for t in clocks[key]),
            successful=len(ok),div_mean=np.mean([float(r["div_mean"]) for r in ok]) if ok else None,
            div_peak=max((float(r["div_peak"]) for r in ok),default=None),
            checked_steps=sum(int(r["checked_steps"]) for r in rows[key]),
            nonfinite=sum(int(r["nonfinite"]) for r in rows[key])))
    common.save(dst/"native.csv",native)


def run(out,work=None,spool=None,folder=None,cache=None):
    jobs,cfg=required()
    dst=out/C.name
    header,rows,prices,clocks=ledger(dst,jobs,cfg)
    if any((work,spool,folder,cache)):
        if not all((work,spool,folder,cache)):
            raise ValueError("all raw locations required")
        trace=[]
        with bind(grade,load_input=inputs,verified_info=blind.verified_info,
                    iter_trajectories=blind.iter_trajectories,
                    health_blocks=lambda *a:audit_blocks(*a,trace)):
            grade.pack(C,header,jobs,rows,clocks,dst,work,spool,folder,cache/C.name)
        common.save(dst/"velocity.csv",trace)
        (dst/"velocity.sha256").write_text(digest(dst/"velocity.csv")+"  velocity.csv\n")
    judge(dst,jobs,cfg,rows,prices,clocks)


if __name__=="__main__":
    opt=ArgumentParser(description=__doc__)
    opt.add_argument("--out",type=Path,required=True)
    for k in ("work","spool","folder","cache"):
        opt.add_argument("--"+k,type=Path)
    run(**vars(opt.parse_args()))
