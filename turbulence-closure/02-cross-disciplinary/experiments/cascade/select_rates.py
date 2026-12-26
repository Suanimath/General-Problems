"""Screen the four families on one calibration trajectory, never the 50 prospective inputs."""
from argparse import ArgumentParser
from pathlib import Path
from dataclasses import asdict
import json,sys
from config import (HERE,ROOT,TUNE,DEV,RESERVE,TRANSPORT,T,RNG,bind,engines,physical,
                    family,choose,options,panel,write_j,digest,read,save,BUDGET)
from validate_tail import approved,templates


def validated(folder):
    approved()
    cert=json.loads((folder/"verified.json").read_text())
    cfg=[asdict(v) for v in templates()]
    checks=read(folder/"checks.csv")
    if (cert["settings"]!=cfg or cert["checks"]!=digest(folder/"checks.csv") or
        any(digest(HERE/p)!=h for p,h in cert["code"].items()) or
        len(checks)!=2*(len(cfg)+2) or cert["count"]!=len(checks) or
        any(not 0.<=float(r["relative"])<1.e-10 for r in checks) or
        [v["group"] for v in cert["notes"]]!=["ladder","jh","ngm6","line"] or
        any([q["start"] for q in v["restarts"]]!=[6,7] for v in cert["notes"])):
        raise ValueError("accelerator or selection signature changed")


def files():
    fixed=[HERE/p for p in (
        "HOLDOUT.md","config.py","line_model.py","observe.py","diagnose_tail.py","validate_tail.py",
        "SCREEN.md","select_rates.py","DERIVATION.md","DEVELOPMENT.md","development/visible.npz",
        "fit/calibration.json","fit/validation.csv","fit/cost.csv","fit/moments.npz","fit/coarse.csv",
        "validation/verified.json","validation/checks.csv")]
    fixed.extend(DEV/f for f in ("roster.py","engine.py","generate.py","factor.py","project.cu",
                       "spin.cu","experiment.py","bounds/stress.py","locked/reserve.json"))
    fixed.extend(RESERVE/f for f in ("panel.py","TUNE.md","cohort.py","study.py","proposals.py",
                       "locked/reserve.json","REGISTER.md","SPLIT.md","source/cache.py",
                       "source/catalog.py","source/stream.py","tuning/plan.json","tuning/choice.json",
                       "tuning/batches.csv","tuning/selection.csv","tuning/windows.csv"))
    fixed.extend(TRANSPORT/p for p in ("executor.py","propagate.py","contract.py","law.py",
                   "lowcost.cu","profile_fit.py","device_fit.py","fit/layers.csv","fit/splitting.csv",
                   "fit/calibration_cost.csv","folded.cu","ring_fit/layers.csv"))
    fixed.append(ROOT/"halo"/"calibrate_memory.py")
    return fixed


def preset(jobs):
    return dict(entrants=[asdict(j) for j in jobs.values()],seed=RNG,
                origins=list(panel.ORIGINS),horizon=panel.HORIZON,burn=panel.BURN,
                sources={str(p.relative_to(ROOT)):digest(p) for p in files()})


def fit(folder,dev,resume):
    # Reuse the preceding setup, continuation, timing and incremental screen writer.
    sys.path.insert(0,str(ROOT/"halo"))
    import calibrate_memory as screen
    with physical(),bind(screen,certified=lambda:validated(HERE/"validation"),options=options,
                        preset=preset,implementation=engines):
        screen.fit(folder,dev,resume)


def rows(jobs,summary,observations):
    if list(jobs)!=[r["tag"] for r in summary] or any(r["tag"] not in jobs for r in observations):
        raise ValueError("incomplete development set")
    table=[]
    for key,b in zip(jobs,summary,strict=True):
        j=jobs[key]
        data=[r for r in observations if r["tag"]==key]
        ids=[int(r["origin"]) for r in data]
        if (len(data)+int(b["failed"])!=len(panel.ORIGINS) or ids!=sorted(set(ids)) or
           not set(ids)<=set(panel.ORIGINS) or int(b["requests"])!=int(b["repairs"]) or
           int(b["requests"])<0 or float(b["units"])!=len(panel.ORIGINS)*j.work(64,panel.HORIZON)):
            raise ArithmeticError("bad cost, record or protection ledger")
        ok=len(data)==len(panel.ORIGINS)
        price=j.work(64,T)
        table.append(dict(tag=key,family=family(j),complete=ok,within=bool(price<=BUDGET),
               requests=int(b["requests"]),loss=panel.loss(data) if ok else None,
               first=float(data[0]["first_field"]) if ids and not ids[0] else None,
               work=price,ratio=price/BUDGET,seconds=float(b["wall_s"]),device=float(b["device_s"])))
    return table


def choice(folder=TUNE,create=False):
    validated(HERE/"validation")
    jobs=options()
    meta=json.loads((folder/"plan.json").read_text())
    if any(meta[k]!=v for k,v in preset(jobs).items()):
        raise ValueError("wrong preset")
    summary=read(folder/"batches.csv")
    screen=rows(jobs,summary,read(folder/"windows.csv"))
    selected=choose(screen)
    if create:
        save(folder/"selection.csv",screen)
    if read(folder/"selection.csv")!=[{k:("" if v is None else str(v)) for k,v in row.items()}
                                        for row in screen]:
        raise ArithmeticError("derived screening table changed")
    funds={k:sum(float(b[k]) for b in summary) for k in ("wall_s","device_s","setup_s","units")}
    record=dict(selected=selected,costs=funds,files={k:digest(folder/k) for k in
                ("plan.json","compile.json","batches.csv","windows.csv","selection.csv")})
    target=folder/"choice.json"
    if create and not target.exists():
        write_j(target,record)
    if json.loads(target.read_text())!=record:
        raise ValueError("selection mismatch")
    return {k:jobs[v["tag"]] for k,v in selected.items()},record


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("folder",type=Path)
    cli.add_argument("--dev",type=Path)
    cli.add_argument("--resume",action="store_true")
    arg=cli.parse_args()
    if arg.dev:
        fit(arg.folder,arg.dev,arg.resume)
    print(choice(arg.folder,True)[1])
