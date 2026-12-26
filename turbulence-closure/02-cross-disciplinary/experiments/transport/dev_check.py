"""Small, deliberately dependent validation windows for cost and response screening."""
from argparse import ArgumentParser
from dataclasses import replace,asdict
from pathlib import Path
import numpy as np
from contract import Entrant,Model,Trial,read,save
from law import RINGS
from executor import Executor,cp,compile_plan,after_recovery
from sweep_dev import ORIGINS,series,assess
from runner import handoff
from validate_gpu import fixture


def new(tag,m,k,cap=.145,pulse=.088,**kw):
    options=dict(scheme="wide4")
    if m in RINGS:
        options.update(every=4)
    options.update(kw)
    p=Model(m,k,cap,**options)
    e=replace(p,k=2*k,cap=pulse) if pulse is not None else None
    return Entrant(tag,"kf",p,e)


def development():
    a=[]
    for m in ("joint","flux","edge","line","ring","jh"):
        for k in (80,112,144,176,208):
            a.append(new(f"{m}_{k}",m,k))
    for m in ("joint","line","ring"):
        for k in (112,160):
            for key,o in (
               ("free",dict(guard=False)),("tilt",dict(angular=True)),
               ("original",dict(scheme="if4")),("nocap",dict(cap=0.,pulse=0.)),
               ("slow",dict(cap=.11)),("quick",dict(cap=.18,pulse=.115)),
               ("fixed",dict(pulse=None)),("low",dict(rate=.75)),
               ("high",dict(rate=1.25)),("adv",dict(mapping="advection"))):
                a.append(new(f"{m}_{key}_{k}",m,k,**o))
            if m in RINGS:
                for r in (1,2):
                    a.append(new(f"{m}_more{r}_{k}",m,k,every=r))
            else:
                a.append(new(f"joint_symmetric_{k}",m,k,mapping="symmetric"))
    for k in (112,160):
        for m in ("visible","ngm6","ngm4","positive"):
            a.append(new(f"{m}_{k}",m,k))
        for A in (1.1,1.35,1.63):
            a.append(new(f"jh_{k}_A{round(A*100)}","jh",k,A=A))
    for k in (32,48):
        for m in ("ngm6","jh","fast"):
            t=Trial(f"regular_{m}_{k}",m,k,"cn",pulse=6)
            a.append(Entrant(t.tag,"kf",baseline=t))
    if len({j.tag for j in a})!=len(a):
        raise ValueError("duplicate method")
    np.random.default_rng(2026122611).shuffle(a)
    return a


def test_switch():
    """Transfer clocks, failed members, multistep buffers. Verify bitwise continuation."""
    for m in ("joint","line"):
        j=new("smoke",m,48,angular=True)
        engine=Executor(j,32,2)
        other=Executor(j,32,2)
        x=np.stack([fixture(32,18),fixture(32,29)])
        a,_,_=engine.block(x,0,6)
        b,w,_=engine.block(None,6,2)
        if not np.array_equal(a[-1],b[0]) or np.any(w[:,4]!=j.steps(8)):
            raise ArithmeticError("switch status")
        handoff(engine.current(8),other.current(8),8)
        other.frames=8
        after_recovery(other,8)
        r,s,_=engine.block(None,8,2)
        h,v,_=other.block(None,8,2)
        if (not np.array_equal(r,h) or not np.array_equal(s,v) or np.any(v[:,5]) or
                not np.all(v[:,4]==j.steps(10))):
            raise ArithmeticError("resumed history")
        engine.close()
        other.close()


def record(j,ref):
    n=ref.shape[-2]
    batch=ref.shape[1]
    plan=Executor(j,n,batch)
    time=dict(wall_s=0.,device_s=0.,transfer_s=0.,transfer_device_s=0.)
    out=[ref[0]]
    try:
        for t in range(0,30,6):
            a,o,d=plan.block(None if t else ref[0],t,6)
            if t and not np.array_equal(a[0],out[-1]):
                raise ArithmeticError("step rate transition")
            for k in time:
                time[k]+=d[k]
            out.extend(a[1:])
    finally:
        plan.close()
    report=assess(np.stack(out),ref,o,j.steps(30),6)
    extra={k:None for k in asdict(Model("joint",80))}
    if j.main:
        extra.update(asdict(j.main))
    else:
        extra.update(method=j.baseline.model,k=j.k,scheme="cn")
    return dict(tag=j.tag,**extra,pulse=j.pulse,initial=j.early.cap if j.early else None,
                steps=j.steps(30),fft_units=j.work(n,30)*batch,
                setup_s=plan.setup["setup_s"],**time,**report)


def main(root,out,resume):
    if out.exists() and not resume:
        raise FileExistsError(out)
    trials=development()
    compile_plan(trials)
    test_switch()
    print("graph history and switch passed",flush=True)
    raw=series(root,64,ORIGINS,30)
    rows=read(out) if resume and out.exists() else []
    if [r["tag"] for r in rows]!=[j.tag for j in trials[:len(rows)]]:
        raise ValueError("trial list changed")
    for j in trials[len(rows):]:
        r=record(j,raw)
        rows.append(r)
        print(len(rows),j.tag,*(r[k] for k in ("wall_s","failures","projects",
                   "quiet_log","quiet_pooled","initial_field")),flush=True)
        save(out,rows)
        cp.get_default_memory_pool().free_all_blocks()


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--resume",action="store_true")
    main(**vars(p.parse_args()))
