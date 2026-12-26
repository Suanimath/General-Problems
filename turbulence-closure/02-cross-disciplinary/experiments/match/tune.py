"""Development only, at the lower transform budget implied by the pretrained model."""
from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from rules import (cheap, STABLE, FULL, Interpolation, budget, Model, Entrant, replace,
                   HERE, digest, array_id)
from cohort import write_j
import panel


def designs():
    jobs=[]
    for cap in (.145,.165,.185):
        for rate in (.5,1.,1.5,2.):
            name=f"micro{round(cap*1000)}_{round(rate*100)}"
            jobs.append(cheap(name,56,cap,rate))
    for cap in (.145,.18):
        for A in (1.12,1.35,1.5,1.63,2.,2.5):
            name=f"small{round(cap*1000)}_{round(A*100)}"
            p=Model("jh",64,cap,A=A,scheme="wide4")
            jobs.append(Entrant(name,"kf",p,replace(p,k=128,cap=.088)))
    for c in (FULL,STABLE):
        if any(budget(c,p)>=budget(c,Interpolation()) for p in jobs):
            raise ArithmeticError("one of the designs has too many transforms")
    np.random.default_rng(2026122651).shuffle(jobs)
    return {j.tag:j for j in jobs}


def choose(rows):
    d={}
    for key in ("micro","small"):
        valid=[r for r in rows if r["tag"].startswith(key) and r["complete"]]
        if not valid:
            d[key]=None
            continue
        d[key]=min(valid,key=lambda r:(int(r["triggers"])>0,r["criterion"],r["tag"]))["tag"]
    return d


def select(folder):
    scores=[]
    jobs=designs()
    ledger=panel.read(folder/"batches.csv")
    windows=panel.read(folder/"windows.csv")
    if [a["tag"] for a in ledger]!=list(jobs):
        raise ValueError("unrecognized trials")
    for row in ledger:
        tag=row["tag"]
        details=[s for s in windows if s["tag"]==tag]
        ok=int(row["failed"])==0
        if len(details)+int(row["failed"])!=len(panel.ORIGINS):
            raise ValueError("window count")
        scores.append(dict(tag=tag,complete=ok,triggers=int(row["requests"]),
                          criterion=panel.loss(details) if ok else None,
                          pooled=row["pooled"],units=row["units"]))
    panel.save(folder/"selection.csv",scores)
    result=choose(scores)
    write_j(folder/"choice.json",dict(winners=result,budget={k:sum(float(r[k]) for r in ledger)
                    for k in ("wall_s","device_s","setup_s","units")}))
    print("selection",result)


def fit(folder,dev,resume):
    from executor import cp,compile_plan
    from sweep_dev import series
    folder.mkdir(parents=True,exist_ok=True)
    jobs=designs()
    ref=series(dev,64,panel.ORIGINS,panel.HORIZON)
    plan=folder/"plan.json"
    header=dict(jobs=[asdict(p) for p in jobs.values()],input=array_id(ref),
               code={p.name:digest(p) for p in (HERE/"tune.py",HERE/"rules.py",
                          panel.ROOT/"panel.py",HERE/"TUNE.md")})
    batches=folder/"batches.csv"
    data=folder/"windows.csv"
    if plan.exists():
        if not resume or json.loads(plan.read_text())!=header:
            raise ValueError("scheduled panel already exists or is different")
    else:
        write_j(plan,header)
    metrics=panel.read(batches) if batches.exists() else []
    done=[r["tag"] for r in metrics]
    if list(jobs)[:len(done)]!=done:
        raise ValueError("order mismatch")
    samples=[r for r in panel.read(data) if r["tag"] in done] if data.exists() else []
    compile_plan(jobs.values())
    for tag,j in list(jobs.items())[len(done):]:
        x,o,cost=panel.measurements(j,ref)
        parts,score=panel.diagnostics_for(x,ref,o)
        samples.extend(dict(tag=tag,**r) for r in parts)
        metrics.append(dict(tag=tag,failed=int((o[:,5]>0).sum()),requests=int(o[:,19].sum()),
                            pooled=score.get("pooled"),output=array_id(x),**cost))
        if samples:
            panel.save(data,samples)
        panel.save(batches,metrics)
        print(len(metrics),tag,len(parts),score.get("pooled"),flush=True)
        cp.get_default_memory_pool().free_all_blocks()


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--dev",type=Path)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if a.dev:
        fit(**vars(a))
    select(a.folder)
