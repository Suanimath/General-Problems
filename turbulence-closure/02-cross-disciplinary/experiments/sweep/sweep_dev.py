"""Development only. Refuses any directory not matching validation track zero."""
import argparse
from dataclasses import asdict
import hashlib
from pathlib import Path
import numpy as np
from schedule import development,lowpass,save,read,H
from runner import Plan,compile_all,cp
from development import validation
from metrics_long import errors,distance,reduce_window,first_step
from device_io import diagnostics

PREFIX="a211204a6853ef05f57538dfa098f12afafec68ddb323688832216e35edef4d3"
ORIGINS=(0,1,2,4,8,16,32,64,96,128,192,224,250,300,360,400)


def confirm(root):
    h=hashlib.sha256((root/"validation.header").read_bytes())
    for t in range(0,500,4):
        h.update((root/f"frames-{t:03d}.raw").read_bytes())
    if h.hexdigest()!=PREFIX:
        raise ValueError("pilot may use KF256 validation track 0 only")


def series(root,n,starts,horizon):
    confirm(root)
    fields=np.stack([lowpass(validation(root,t),n) for t in range(500)])
    return fields[np.arange(horizon+1)[:,None]+np.array(starts)[None,:]]


def assess(w,ref,o,steps,burn):
    for v in o:
        diagnostics(v,steps)
    ok=o[:,5]==0
    failed=int((~ok).sum())
    d=dict(failures=failed,successes=int(ok.sum()),projects=int(o[:,7].sum()),
           protected=int((o[:,7]>0).sum()),min_gain=o[:,8].min(),gap=o[:,10].max())
    for group,select in (("all",ok),("initial",ok&(np.arange(len(o))==0)),
                           ("quiet",ok&(np.array(ORIGINS)>=16))):
        keys=("log","pooled","d_E","d_Z","field","energy","energy_drift","tail")
        a=dict.fromkeys([group+"_"+k for k in keys])
        if select.any():
            y,q,_=reduce_window(w,burn,select)
            r,p,_=reduce_window(ref,burn,select)
            m=errors(y,r,q,p,w.shape[-2])
            one=first_step(w,ref,select)[select,0].mean()
            pooled=distance(y[select].mean(axis=0),r[select].mean(axis=0),w.shape[-2])[0]
            def mean(k):
                return m[k][select].mean()
            stat=(mean("log_E"),pooled,mean("d_E"),mean("d_Z"),one,mean("energy_abs"),
                  mean("energy_drift_abs"),mean("hi_Z_abs"))
            a.update({group+"_"+k:v for k,v in zip(keys,stat,strict=True)})
        d.update(a)
    return d


def run_trial(j,ref,horizon,burn):
    n=ref.shape[-2]
    b=ref.shape[1]
    e=Plan(j,n,b)
    t=dict(wall_s=0.,device_s=0.,transfer_s=0.,transfer_device_s=0.)
    out=[ref[0]]
    try:
        for h in range(0,horizon,6):
            a,o,d=e.block(None if h else ref[0],h,6)
            if h and not np.array_equal(a[0],out[-1]):
                raise ArithmeticError("discontinuous simulation")
            for k in t:
                t[k]+=d[k]
            out.extend(a[1:])
    finally:
        e.close()
    r=assess(np.stack(out),ref,o,j.steps(horizon),burn)
    return dict(**asdict(j),steps=j.steps(horizon),fft_units=j.work(n,horizon)*b,
                setup_s=e.setup["setup_s"],**t,**r)


def main(root,out,resume):
    ref=series(root,64,ORIGINS,30)
    compile_all()
    plans=development()
    np.random.default_rng(2026122602).shuffle(plans)
    rows=read(out) if resume else []
    if out.exists() and not resume:
        raise FileExistsError(out)
    if [r["tag"] for r in rows]!=[j.tag for j in plans[:len(rows)]]:
        raise ValueError("inconsistent pilot order")
    for j in plans[len(rows):]:
        r=run_trial(j,ref,30,6)
        rows.append(r)
        print(len(rows),j.tag,*(r[k] for k in ("wall_s","failures","projects","all_log",
                           "initial_field","quiet_log")),flush=True)
        save(out,rows)
        cp.get_default_memory_pool().free_all_blocks()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--resume",action="store_true")
    main(**vars(p.parse_args()))
