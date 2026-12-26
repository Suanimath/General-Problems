"""Select fixed numerical settings on KF256 validation trajectory zero only."""
from argparse import ArgumentParser
from dataclasses import replace,asdict
from pathlib import Path
import numpy as np
from cohort import C, ROOT, TRANSPORT, common, digest, write_j
from contract import Entrant, Trial, Model, save, read
from law import DT
from metrics_long import reduce_window, first_step, errors, distance

ORIGINS=(0,40,90,140,190,240,300,355)
HORIZON=144
BURN=40


def options():
    """Fix the space of candidates before starting the calibration sweep."""
    jobs=[]
    def add(tag,p):
        q=replace(p,k=2*p.k,cap=.088)
        jobs.append(Entrant(tag,"kf",p,q))
    for k in (112,128,144):
        for cap in (.145,.165,.185):
            for rate in (1.,1.25,1.50):
                add(f"layer{k}_{round(cap*1000)}_{round(rate*100)}",
                    Model("line",k,cap,rate=rate,scheme="wide4",every=4,folded=True))
    for A in (1.12,1.35,1.50,1.63,2.,2.5):
        code=round(A*100)
        for k in (128,160):
            add(f"ijh{k}_{code}",Model("jh",k,.165,scheme="wide4",A=A))
        for group,k,fam,pulse in (("safe",48,"guard",0),("rapid",144,"sweep",6)):
            t=Trial(f"{group}{code}","jh",k,fam,pulse=pulse,jh_gain=(2./A)**1.5)
            jobs.append(Entrant(t.tag,"kf",baseline=t))
    # Prior fixed settings to compare, excluded from selection.
    from kf_proposals import roster
    old=roster(common.KEYS["whole"])
    for r in old["jobs"]:
        if r["tag"] in {"jh","strip","ngm6","two","fast"}:
            jobs.append(common.restore_spec(r))
    jobs.append(Entrant("two_head","kf",baseline=Trial("two_head","balance",144,"sweep",
                                                        pulse=6,tail=1.,edge=True)))
    if len(jobs)!=57 or len(set(m.tag for m in jobs))!=len(jobs):
        raise ArithmeticError("incomplete roster")
    np.random.default_rng(2026122635).shuffle(jobs)
    return {j.tag:j for j in jobs}


def family(tag):
    for key in ("layer","ijh","safe","rapid"):
        if tag.startswith(key):
            return key
    return "previous"


def measurements(j,reference):
    """Longer development windows, with per-block advancement charges."""
    from executor import Executor
    from device_io import diagnostics
    e=Executor(j,C.n,len(ORIGINS))
    values=[reference[0]]
    timers=dict(device_s=0.,wall_s=0.)
    try:
        for t in range(0,HORIZON,6):
            a,obs,b=e.block(None if t else reference[0],t,6)
            if not np.array_equal(values[-1],a[0]):
                if t or np.linalg.norm(values[-1]-a[0])>1.e-13*np.linalg.norm(a[0]):
                    raise ArithmeticError("not a continuation")
            values.extend(a[1:])
            for k in timers:
                timers[k]+=b[k]
        for o in obs:
            diagnostics(o,j.steps(HORIZON))
    finally:
        e.close()
    return np.stack(values),obs,dict(**timers,setup_s=e.setup["setup_s"],
                            units=j.work(C.n,HORIZON)*len(ORIGINS))


def diagnostics_for(w,ref,obs):
    ok=obs[:,5]==0
    if not ok.any():
        return [],{}
    y,q,_=reduce_window(w,BURN,ok)
    z,t,_=reduce_window(ref,BURN,ok)
    f=first_step(w,ref,ok)
    v=errors(y,z,q,t,C.n)
    parts=[]
    for idx in range(len(ok)):
        if not ok[idx]:
            continue
        use=ok.copy()
        use[idx]=False
        pooled=(distance(y[use].mean(0),z[use].mean(0),C.n)[0] if use.any() else None)
        row=dict(origin=ORIGINS[idx],first_field=f[idx,0],first_velocity=f[idx,1],
                 drop_pool=pooled,**{k:v[k][idx] for k in
                    ("log_E","d_E","d_Z","energy_abs","enstrophy_abs","energy_drift_abs",
                     "enstrophy_drift_abs")})
        parts.append(row)
    return parts,dict(pooled=distance(y[ok].mean(0),z[ok].mean(0),C.n)[0])


def loss(rows):
    """Maximum leave-one-window-out score. All windows are statistically dependent."""
    if [int(r["origin"]) for r in rows]!=list(ORIGINS):
        raise ValueError("all eight windows required")
    x=np.array([[float(r[k]) for k in ("log_E","d_E","d_Z","drop_pool")] for r in rows])
    if not np.isfinite(x).all() or np.any(x<0):
        raise ValueError("invalid scores")
    loo=(x.sum(axis=0)-x)/(len(x)-1)
    return float(np.max(.5*loo[:,0]+.3*x[:,3]+.1*loo[:,1]+.1*loo[:,2]))


def rank(data):
    metrics={r["tag"]:r for r in read(data/"batches.csv")}
    values=read(data/"windows.csv")
    jobs=options()
    if list(metrics)!=list(jobs) or not all(r["tag"] in jobs for r in values):
        raise ValueError("incomplete screening")
    results=[]
    for name,j in jobs.items():
        r=metrics[name]
        records=[s for s in values if s["tag"]==name]
        done=len(ORIGINS)-int(r["failed"])
        if done!=len(records):
            raise ValueError("missing window")
        complete=done==len(ORIGINS)
        criterion=loss(records) if complete else None
        group=family(name)
        if group=="layer":
            # Inference quality and stability requirements on the development trajectory.
            eligible=complete and not int(r["requests"]) and float(records[0]["first_field"])<=.35
        else:
            eligible=complete and group!="previous"
        results.append(dict(tag=name,category=group,complete=complete,eligible=eligible,
            criterion=criterion,first=float(records[0]["first_field"]) if records and
               int(records[0]["origin"])==0 else None,requests=r["requests"],wall_s=r["wall_s"],
            offline_device=r["device_s"],units=r["units"]))
    return results


def choose(scores):
    picks={}
    for key in ("layer","ijh","safe","rapid"):
        results=[r for r in scores if r["category"]==key and r["eligible"]]
        if not results:
            picks[key]=None
            continue
        best=min(r["criterion"] for r in results)
        # If near indistinguishable on a single calibration track, prefer lower complexity.
        near=[r for r in results if r["criterion"]<=best+.002]
        picks[key]=min(near,key=lambda r:(float(r["units"]),r["criterion"],r["tag"]))["tag"]
    return picks


def summarize(folder):
    scores=rank(folder)
    save(folder/"selection.csv",scores)
    r=choose(scores)
    write_j(folder/"choice.json",dict(winners=r,
             budget={k:sum(float(v[k]) for v in read(folder/"batches.csv"))
                      for k in ("wall_s","device_s","setup_s","units")},
             inputs={k:digest(folder/k) for k in ("batches.csv","windows.csv","selection.csv")}))
    print("selected",r)


def fit(dev,folder,resume):
    from executor import cp,compile_plan
    from sweep_dev import series
    folder.mkdir(parents=True,exist_ok=True)
    jobs=options()
    ref=series(dev,C.n,ORIGINS,HORIZON)
    trials=folder/"batches.csv"
    windows=folder/"windows.csv"
    pins=dict(methods=[asdict(x) for x in jobs.values()],origins=list(ORIGINS),
              input=common.array_id(ref),code=digest(ROOT/"panel.py"),scoring=digest(ROOT/"TUNE.md"))
    header=folder/"plan.json"
    if header.exists():
        import json
        if not resume or pins!=json.loads(header.read_text()):
            raise ValueError("screening is already in progress or specifications changed")
    else:
        write_j(header,pins)
    summary=read(trials) if trials.exists() else []
    if [r["tag"] for r in summary]!=list(jobs)[:len(summary)]:
        raise ValueError("wrong order")
    details=([r for r in read(windows) if r["tag"] in list(jobs)[:len(summary)]]
             if windows.exists() else [])
    compile_plan(jobs.values())
    for key,j in list(jobs.items())[len(summary):]:
        w,obs,cost=measurements(j,ref)
        v,d=diagnostics_for(w,ref,obs)
        details.extend(dict(tag=key,**r) for r in v)
        events=int(obs[:,7].sum())
        summary.append(dict(tag=key,failed=int((obs[:,5]>0).sum()),events=events,
             requests=int(obs[:,19].sum()) if j.main else events,
             pooled=d.get("pooled"),output=common.array_id(w),**cost))
        if details:
            save(windows,details)
        save(trials,summary)
        cp.get_default_memory_pool().free_all_blocks()
        print(len(summary),key,len(v),events,round(cost["wall_s"],3),d.get("pooled"),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--dev",type=Path)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if a.dev:
        fit(a.dev,a.folder,a.resume)
    summarize(a.folder)
