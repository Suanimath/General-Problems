"""Fixed 24-way selection, restricted to the developer's single KF256 trajectory."""
from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
import json
import numpy as np
from lattice import HERE,Memory,TRANSPORT
from memory_dispatch import C,common,bind,make,digest,implementation,DEV,RESERVE,write_j
from replay_fit import recompute,fingerprints
import panel

SEED=2026122690
FALLBACK="odd144_145_150"
TUNING=HERE/"tuning"


def options():
    jobs=[]
    for k in (112,128,144):
        for cap in (.145,.165):
            for rate in (1.,1.25,1.5,1.75):
                tag=f"odd{k}_{round(cap*1000)}_{round(rate*100)}"
                jobs.append(make(tag,Memory("joint",k,cap,rate=rate)))
    if len(jobs)!=24 or len({j.tag for j in jobs})!=24:
        raise ArithmeticError("screen changed")
    np.random.default_rng(SEED).shuffle(jobs)
    return {j.tag:j for j in jobs}


def measures(jobs,summary,records):
    if (list(jobs)!=[r["tag"] for r in summary] or any(r["tag"] not in jobs for r in records)):
        raise ValueError("incomplete evaluation")
    entries=[]
    for r,(key,j) in zip(summary,jobs.items(),strict=True):
        part=[d for d in records if d["tag"]==key]
        complete=len(part)==len(panel.ORIGINS)
        first=(float(part[0]["first_field"]) if part and int(part[0]["origin"])==0 else None)
        if (len(part)+int(r["failed"])!=len(panel.ORIGINS) or
            len(set(int(d["origin"]) for d in part))!=len(part) or
            any(int(d["origin"]) not in panel.ORIGINS for d in part) or
            int(r["requests"])<0 or int(r["repairs"])!=int(r["requests"])):
            raise ValueError("lost window or protection event")
        units=j.work(C.n,panel.HORIZON)*len(panel.ORIGINS)
        if float(r["units"])!=units:
            raise ArithmeticError("incorrect cost")
        entries.append(dict(tag=key,complete=complete,requests=int(r["requests"]),
          first=first,loss=panel.loss(part) if complete else None,units=units,
          eligible=bool(complete and not int(r["requests"]) and first<=.35),
          wall_s=float(r["wall_s"]),device_s=float(r["device_s"])))
    return entries


def choose(entries):
    good=[r for r in entries if r["eligible"]]
    if not good:
        return FALLBACK,False
    cap=min(r["loss"] for r in good)+.002
    near=[r for r in good if r["loss"]<=cap]
    return min(near,key=lambda r:(r["units"],r["loss"],r["tag"]))["tag"],True


def files():
    sources=[HERE/h for h in (
        "PLAN.md","MODEL.md","CHECKS.md","lattice.py","identify.py","padded.py",
        "physical.py","validate_memory.py","replay_fit.py","calibrate_memory.py",
        "memory_dispatch.py","validation/proof.json","validation/records.csv","fit/provenance.json",
        "fit/calibration.csv","fit/layers.csv","fit/check.csv","fit/validation.csv","fit/moments.npz")]
    sources.extend(DEV/h for h in ("roster.py","engine.py","generate.py","factor.py","project.cu",
                      "spin.cu","experiment.py","bounds/stress.py","locked/reserve.json"))
    sources.extend(RESERVE/h for h in ("panel.py","TUNE.md","cohort.py","study.py","proposals.py",
                 "locked/reserve.json","SPLIT.md","REGISTER.md","source/cache.py",
                 "source/catalog.py","source/stream.py","tuning/plan.json","tuning/choice.json",
                 "tuning/batches.csv","tuning/selection.csv","tuning/windows.csv"))
    sources.extend(TRANSPORT/h for h in ("executor.py","propagate.py","contract.py","law.py",
                   "lowcost.cu","angular.py","profile_fit.py","device_fit.py","fit/layers.csv",
                   "fit/angular.csv","fit/splitting.csv","fit/calibration_cost.csv"))
    return sources


def certified():
    recompute()
    folder=HERE/"validation"
    check=json.loads((folder/"proof.json").read_text())
    fingerprints(HERE,check["code"])
    rows=common.read(folder/"records.csv")
    if (check["size"]!=111 or len(rows)!=111 or check["records"]!=digest(folder/"records.csv") or
        check["fit"]!=digest(HERE/"fit"/"provenance.json")):
        raise ValueError("invalid accelerator gate")
    for record,(source,k) in zip(check["restarts"],(("kf",144),("kf",288),("case1",112)),strict=True):
        want=[k*2 if source=="kf" else 0,0,0]
        if record!=dict(src=source,k=k,host=want,device=want,injected=k+1):
            raise ArithmeticError("unexpected checkpoint events")
    from validate_memory import methods
    expected=[(src,n,p,j) for src,n in (("kf",64),("case1",128)) for p in methods(n) for j in range(3)]
    limits=dict(rhs=5.e-12,rhs_hidden=5.e-11,all_history=1.e-10,observed=1.e-10,history_hidden=5.e-10)
    for r,(src,n,p,j) in zip(rows,expected,strict=True):
        if ((r["src"],int(r["n"]),int(r["member"]))!=(src,n,j) or
                any(r[k]!=str(v) for k,v in asdict(p).items()) or
                any(not 0<=float(r[k])<=v for k,v in limits.items())):
            raise ArithmeticError("failed validation")


def preset(jobs):
    return dict(entrants=[asdict(j) for j in jobs.values()],seed=SEED,
        origin=list(panel.ORIGINS),horizon=panel.HORIZON,burn=panel.BURN,
        sources={str(p.relative_to(HERE.parent)):digest(p) for p in files()})


def fit(folder,dev,resume=False):
    certified()
    import executor
    from sweep_dev import series
    from device_io import device_info
    folder.mkdir(exist_ok=True,parents=True)
    jobs=options()
    ref=series(dev,C.n,panel.ORIGINS,panel.HORIZON)
    lock=dict(**preset(jobs),fields=common.array_id(ref),hardware=device_info())
    path=folder/"plan.json"
    if path.exists():
        if not resume or json.loads(path.read_text())!=lock:
            raise ValueError("changed settings or developer fields")
    else:
        write_j(path,lock)
    trials=folder/"batches.csv"
    windows=folder/"windows.csv"
    summary=common.read(trials) if trials.exists() else []
    keys=[r["tag"] for r in summary]
    if keys!=list(jobs)[:len(keys)]:
        raise ValueError("wrong order of trials")
    detail=([r for r in common.read(windows) if r["tag"] in keys] if windows.exists() else [])
    engine,compile_plan=implementation()
    t=compile_plan(jobs.values())
    if not (folder/"compile.json").exists():
        write_j(folder/"compile.json",dict(shared_s=t))
    with bind(executor,Executor=engine):
        for tag,j in list(jobs.items())[len(summary):]:
            y,v,timing=panel.measurements(j,ref)
            records,extra=panel.diagnostics_for(y,ref,v)
            detail.extend(dict(tag=tag,**r) for r in records)
            repairs=int(v[:,7].sum())
            calls=int(v[:,19].sum())
            summary.append(dict(tag=tag,failed=int((v[:,5]>0).sum()),repairs=repairs,
                   requests=calls,pooled=extra.get("pooled"),output=common.array_id(y),**timing))
            if detail:
                common.save(windows,detail)
            common.save(trials,summary)
            executor.cp.get_default_memory_pool().free_all_blocks()
            print(len(summary),tag,len(records),"requests",calls,
                  round(timing["wall_s"],3),extra.get("pooled"),flush=True)


def selected(folder=TUNING,save=False):
    certified()
    jobs=options()
    header=json.loads((folder/"plan.json").read_text())
    if any(header[key]!=v for key,v in preset(jobs).items()):
        raise ValueError("development settings changed")
    batches=common.read(folder/"batches.csv")
    entries=measures(jobs,batches,common.read(folder/"windows.csv"))
    tag,passed=choose(entries)
    if save:
        common.save(folder/"selection.csv",entries)
    # Check the human-readable tabulation too, without rounding floats on disk.
    if common.read(folder/"selection.csv")!=[
          {k:("" if v is None else str(v)) for k,v in r.items()} for r in entries]:
        raise ValueError("changed selection")
    spec=dict(tag=tag,passed=passed,budget={k:sum(float(v[k]) for v in batches)
              for k in ("wall_s","device_s","setup_s","units")},
              files={k:digest(folder/k) for k in ("plan.json","batches.csv","windows.csv",
                                                "compile.json","selection.csv")})
    path=folder/"choice.json"
    if save and not path.exists():
        write_j(path,spec)
    if json.loads(path.read_text())!=spec:
        raise ValueError("changed winner")
    return jobs[tag],spec


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("out",type=Path)
    a.add_argument("--dev",type=Path)
    a.add_argument("--resume",action="store_true")
    args=a.parse_args()
    if args.dev:
        fit(args.out,args.dev,args.resume)
    print("selected",selected(args.out,save=True))
