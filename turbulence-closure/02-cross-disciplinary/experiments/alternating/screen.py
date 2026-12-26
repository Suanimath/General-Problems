"""Select on validation member zero only. All 8 overlapping windows stay dependent."""
from argparse import ArgumentParser
from dataclasses import asdict,replace
import json
from pathlib import Path
import numpy as np
from design import Design,HERE,N
from dispatch import C,digest,common,implementation,make,previous,bind,write_j,DEV,RESERVE
import panel

SEED=2026122671
RULES=("checker","oct72","oct80")
FORMULAS=("second","third","low")
FALLBACK="line_checker_second_144_145"
CONTROL="vector"


def tag(p):
    return (f"{p.method}_{p.rule}_{p.formula}_{p.k}_"+
            str(round(1000*p.cap) if p.method=="line" else round(100*p.A)))


def options():
    old,_=previous.plan()
    jobs=[old[k] for k in ("vector","ngm6","jh","tuned_clock_jh")]
    for rule in RULES:
        for formula in FORMULAS:
            for k in (128,144,160):
                for cap in (.145,.165):
                    p=Design("line",k,cap,folded=True,every=4,rate=1.5,rule=rule,formula=formula)
                    jobs.append(make(tag(p),p))
            for A in (1.35,1.63,2.):
                p=Design("jh",128,.165,A=A,rule=rule,formula=formula)
                jobs.append(make(tag(p),p))
        for formula in ("cancel","wide"):
            p=Design("line",144,.145,folded=True,every=4,rate=1.5,rule=rule,formula=formula)
            jobs.append(make(tag(p),p))
    if len(jobs)!=91 or len(set(j.tag for j in jobs))!=len(jobs):
        raise ValueError("duplicate or missing settings")
    np.random.default_rng(SEED).shuffle(jobs)
    return {j.tag:j for j in jobs}


def family(j):
    if not isinstance(j.main,Design) or j.main.formula not in FORMULAS:
        return "control"
    return j.main.method


def build(jobs,summary,values):
    if list(jobs)!=[r["tag"] for r in summary] or any(r["tag"] not in jobs for r in values):
        raise ValueError("wrong trial records")
    rows=[]
    for r,(k,j) in zip(summary,jobs.items(),strict=True):
        group=family(j)
        w=[v for v in values if v["tag"]==k]
        if len(w)+int(r["failed"])!=len(panel.ORIGINS):
            raise ValueError("lost failed/successful windows")
        ok=len(w)==len(panel.ORIGINS)
        metric=panel.loss(w) if ok else None
        first=(float(w[0]["first_field"]) if w and int(w[0]["origin"])==0 else None)
        price=j.work(N,C.horizon)
        fraction=price/jobs[CONTROL].work(N,C.horizon)
        if not np.isclose(float(r["units"]),j.work(N,panel.HORIZON)*len(panel.ORIGINS),rtol=1e-12):
            raise ValueError("measurement does not match the proposed gate/FFT cost")
        valid=bool(ok and group!="control" and not int(r["requests"]) and first<=.35 and fraction<=.75)
        rows.append(dict(tag=k,family=group,rule=getattr(j.main,"rule","original"),
                         complete=ok,requests=int(r["requests"]),first=first,loss=metric,
                         fraction=fraction,eligible=valid,units=float(r["units"]),
                         wall_s=float(r["wall_s"]),device_s=float(r["device_s"])))
    return rows


def choose(rows):
    best={}
    for group in ("line","jh"):
        for rule in (None,*RULES):
            items=[r for r in rows if r["family"]==group and r["eligible"] and
                   (rule is None or r["rule"]==rule)]
            key=group if rule is None else group+"_"+rule
            best[key]=None
            if not items:
                continue
            lim=min(r["loss"] for r in items)+.002
            joint=[r for r in items if r["loss"]<=lim]
            best[key]=min(joint,key=lambda r:(r["fraction"],r["loss"],r["tag"]))["tag"]
    return best


def files():
    paths=[HERE/f for f in ("design.py","emit.py","colors.cu","two_grid.py","dispatch.py",
                         "screen.py","TUNE.md","CHECKS.md","gatecheck.py","probe.py",
                         "direct_color.py","validation/validation.json","validation/validation.csv")]
    paths+=[DEV/f for f in ("roster.py","engine.py","generate.py","factor.py","project.cu",
                      "spin.cu","experiment.py","bounds/stress.py","locked/reserve.json")]
    paths+=[RESERVE/f for f in ("panel.py","TUNE.md","cohort.py","study.py","proposals.py",
                 "locked/reserve.json","SPLIT.md","REGISTER.md","source/cache.py",
                 "source/catalog.py","source/stream.py","tuning/plan.json","tuning/choice.json",
                 "tuning/batches.csv","tuning/selection.csv","tuning/windows.csv")]
    return paths


def provenance():
    return {str(p.relative_to(HERE.parent)):digest(p) for p in files()}


def certified():
    from gatecheck import methods
    d=json.loads((HERE/"validation"/"validation.json").read_text())
    tests=common.read(HERE/"validation"/"validation.csv")
    if (any(digest(HERE/k)!=h for k,h in d["code"].items())
            or d["methods"]!=[asdict(p) for p in methods()] or len(tests)!=196
            or d["repair"]["count"]!=7 or d["repair"]["error"]>1.e-10):
        raise ValueError("unverified accelerator")
    def events(rs):
        return sorted((int(r["case"]),int(r["member"]),int(r.get("failed_no_prefix",r.get("fail"))))
                      for r in rs)
    if events(tests)!=events(common.read(HERE/"validation"/"reference-events.csv")):
        raise ValueError("stress case drift")
    for k,v in (("colors",5e-12),("pair",5e-12),("high",5e-10),("trajectory",1e-10)):
        if any(not (0<=float(r[k])<=v) for r in tests):
            raise ValueError("numerical gate failed")


def refit(folder,dev,resume=False):
    certified()
    import executor
    from sweep_dev import series
    from device_io import device_info
    folder.mkdir(exist_ok=True,parents=True)
    jobs=options()
    ref=series(dev,N,panel.ORIGINS,panel.HORIZON)
    pins=dict(entrants=[asdict(j) for j in jobs.values()],seed=SEED,
             origins=list(panel.ORIGINS),horizon=panel.HORIZON,burn=panel.BURN,
             fields=common.array_id(ref),source=provenance(),hardware=device_info())
    head=folder/"plan.json"
    if head.is_file():
        if not resume or pins!=json.loads(head.read_text()):
            raise ValueError("altered plan")
    else:
        write_j(head,pins)
    trials=folder/"batches.csv"
    windows=folder/"windows.csv"
    s=common.read(trials) if trials.is_file() else []
    if [r["tag"] for r in s]!=list(jobs)[:len(s)]:
        raise ValueError("altered chronology")
    detail=([r for r in common.read(windows) if r["tag"] in list(jobs)[:len(s)]]
             if windows.exists() else [])
    engine,compile_plan=implementation()
    t=compile_plan(jobs.values())
    if not (folder/"compile.json").is_file():
        write_j(folder/"compile.json",dict(shared_s=t))
    with bind(executor,Executor=engine):
        for k,j in list(jobs.items())[len(s):]:
            y,v,timers=panel.measurements(j,ref)
            row,stats=panel.diagnostics_for(y,ref,v)
            detail.extend(dict(tag=k,**d) for d in row)
            count=int(v[:,7].sum())
            calls=int(v[:,19].sum()) if j.main else count
            s.append(dict(tag=k,failed=int((v[:,5]>0).sum()),repairs=count,
                   requests=calls,pooled=stats.get("pooled"),output=common.array_id(y),**timers))
            if detail:
                common.save(windows,detail)
            common.save(trials,s)
            executor.cp.get_default_memory_pool().free_all_blocks()
            print(len(s),k,"failed",s[-1]["failed"],"projects",calls,
                  round(timers["wall_s"],3),stats.get("pooled"),flush=True)


def selected(folder,save=False):
    certified()
    plan=json.loads((folder/"plan.json").read_text())
    jobs=options()
    if plan["entrants"]!=[asdict(j) for j in jobs.values()] or plan["source"]!=provenance():
        raise ValueError("development screen changed")
    trials=common.read(folder/"batches.csv")
    rows=build(jobs,trials,common.read(folder/"windows.csv"))
    winners=choose(rows)
    path=folder/"choice.json"
    if save:
        common.save(folder/"selection.csv",rows)
    data=dict(winners=winners,budget={k:sum(float(v[k]) for v in trials)
             for k in ("wall_s","device_s","setup_s","units")},
             fingerprints={k:digest(folder/k) for k in ("batches.csv","windows.csv",
                           "selection.csv","plan.json","compile.json")})
    if save and not path.exists():
        write_j(path,data)
    if data!=json.loads(path.read_text()):
        raise ValueError("selection record changed")
    return jobs,winners


if __name__=="__main__":
    q=ArgumentParser(description=__doc__)
    q.add_argument("out",type=Path)
    q.add_argument("--dev",type=Path)
    q.add_argument("--resume",action="store_true")
    arg=q.parse_args()
    if arg.dev:
        refit(arg.out,arg.dev,arg.resume)
    print("chosen",selected(arg.out,save=True)[1])
