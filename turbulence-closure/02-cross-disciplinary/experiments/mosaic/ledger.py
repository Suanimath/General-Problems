"""Re-evaluate Mosaic schedules and spectral comparisons with NumPy, without a GPU."""
from argparse import ArgumentParser
import math
from pathlib import Path
import numpy as np
from spec import (config,manifest,crc,names,order,file_name,transforms,save,table,read,dump,
                  GRIDS,END,SEEDS,step_size,MEASURE,REPEATS,MAIN,BASES,SEED,data_id)

SHEETS=("runs","grids","solver","matches","timing_repeats")


def validate(out):
    seals=read(out/"complete.json")
    required={"inputs.json","hardware.json",*(f"seal-{n}.json" for n in GRIDS)}
    if set(seals)!=required or any(crc(out/k)!=d for k,d in seals.items()):
        raise ValueError("missing or changed seal")
    start=read(out/"inputs.json")
    device=read(out/"hardware.json")
    if (start["config"]!=config() or start["code"]!=manifest() or
            device["inputs"]!=seals["inputs.json"] or start["jax"]!="0.12.1"
            or device["versions"]["jax"]!="0.10.0"):
        raise ValueError("code, environment or forecast configuration changed")
    lookup={}
    for n in GRIDS:
        seal=read(out/f"seal-{n}.json")
        clock=out/f"times-{n}.csv"
        if crc(clock)!=seal["times"]:
            raise ValueError("changed timing observations")
        rows=table(clock)
        schedule=[(r,s,pos,m) for r in range(REPEATS+1) for s in SEEDS
                  for pos,m in enumerate(order(n,r,s))]
        if len(rows)!=len(schedule) or len(rows)!=seal["calls"]:
            raise ValueError("unexpected run count")
        files=set()
        for row,(r,s,pos,m) in zip(rows,schedule,strict=True):
            if (tuple(int(row[k]) for k in ("grid","repeat","seed","slot"))!=(n,r,s,pos)
                    or row["solver"]!=m or row["input"]!=start["ids"][str(s)]["grids"][str(n)]["array"]
                    or not 0<float(row["wall_s"])<1200.
                    or row["finite"] not in ("True","False")
                    or len(row["output"])!=64):
                raise ValueError((n,r,s,pos,m,"configuration, cost or field mismatch"))
            if m in BASES:
                if row["plan_s"]:
                    raise ValueError("unexpected separate plan")
            elif (bool(float(row["plan_s"]))!=(not r and s==SEEDS[0])
                    or not 0<=float(row["plan_s"])<=float(row["wall_s"])):
                raise ValueError("inconsistent setup charge")
            f=file_name(n,s,m)
            same=not r or row["output"]==lookup[m,n,s,0]["output"]
            if row["identical"]!=str(same):
                raise ValueError("wrong repeat digest label")
            if not same:
                raise ArithmeticError((n,r,s,m,"non-identical repeats require separate accuracy scoring"))
            files.add(f)
            lookup[m,n,s,r]=row
        if files!=set(seal["files"]):
            raise ValueError("invalid forecast inventory")
    return lookup


def relative(x,y):
    """Uncapped until the final division, with double-precision accumulation."""
    if not np.isfinite(x).all():
        return 2.
    return min(2.,float(np.linalg.norm(x.astype(float)-y)/np.linalg.norm(y.astype(float))))


def point(metrics,target=.1):
    """Independent cost interpolation, including the finite-grid caveat."""
    good=[r for r in metrics["runs"] if not r["diverged"] and r["seconds_per_time"] is not None]
    for i,r in enumerate(good):
        e=r["median_errors"][-1]
        cost=r["seconds_per_time"]
        if e>target:
            continue
        if not i:
            return "coarsest",cost
        a=good[i-1]
        x=a["median_errors"][-1]
        t=(math.log(target/x)/math.log(e/x)) if e else 1.
        return "reached",a["seconds_per_time"]**(1-t)*cost**t
    return ("not_reached" if good else "diverged"),None


def checked_metrics(scores,lookup,m,r):
    grids=[]
    for n in GRIDS:
        runs=[]
        for s in SEEDS:
            z=scores[file_name(n,s,m)]
            runs.append(dict(seed=s,seconds=float(lookup[m,n,s,r]["wall_s"]),
                             failure=z["failure"],errors=z["errors"]))
        work=[v["seconds"]/END for v in runs[1:] if not v["failure"]]
        med=np.median([q["errors"] for q in runs],axis=0)
        grids.append(dict(grid=n,dt=step_size(n),per_seed=runs,median_errors=med.tolist(),
                    diverged=any(v["failure"] for v in runs),
                    seconds_per_time=float(np.median(work)) if work else None))
    gain=grids[1]["median_errors"][0]/grids[-1]["median_errors"][0]
    order=math.log(gain)/math.log(GRIDS[-1]/MEASURE)
    return dict(times=list(range(1,END+1)),coarse_grid=MEASURE,seeds=list(SEEDS),
                runs=grids,error=grids[-1]["median_errors"][-1],order=order,valid=True)


def check_scores(out,lookup):
    data=read(out/"assessment.json")
    if (data["forecast"]!=crc(out/"complete.json") or
            data["fields"]!=crc(out/"scored_fields.npz") or data["jax"]!="0.12.1"):
        raise ValueError("incorrect packed score")
    scores=data["scores"]
    error=0.
    with np.load(out/"scored_fields.npz",allow_pickle=False) as arrays:
        for n in GRIDS:
            for s in SEEDS:
                y=arrays[f"target_{s}"]
                for m in names():
                    f=file_name(n,s,m)
                    z=scores[f]
                    a=arrays[f[:-4]]
                    if (z["id"]!=lookup[m,n,s,0]["output"] or data_id(a)!=z["coarse"]
                            or a.shape!=y.shape or y.shape!=(END,MEASURE,MEASURE,1,2)
                            or (z["failure"] is None)!=(lookup[m,n,s,0]["finite"]=="True")):
                        raise ValueError("archive inconsistent with solver")
                    failed=False
                    for i,e in enumerate(z["errors"]):
                        failed=failed or not np.isfinite(a[i]).all()
                        other=2. if failed else relative(a[i],y[i])
                        if not np.isclose(e,other,atol=2.e-7,rtol=2.e-6):
                            raise ValueError((m,n,s,i,e,other))
                        error=max(error,abs(e-other))
    return data,error


def relative_times(x,y):
    """Resample complete sets of interleaved repetitions. These quantify timing noise only."""
    if len(x)!=REPEATS or len(y)!=REPEATS:
        raise ValueError("missing replicate")
    rng=np.random.default_rng(SEED)
    idx=rng.integers(REPEATS,size=(20000,REPEATS))
    rate=np.median(x[idx],axis=1)/np.median(y[idx],axis=1)
    lo,hi=np.quantile(rate,[.025,.975])
    return np.median(x)/np.median(y),lo,hi


def timing(v):
    return [float(r["wall_s"]) for r in v]


def emit(out):
    lookup=validate(out)
    data,worst=check_scores(out,lookup)
    table_all={}
    summary=[]
    detail=[]
    grids=[]
    pairs=[]
    end=[]
    costs={}
    elapsed={}
    for m in names():
        rows=[checked_metrics(data["scores"],lookup,m,r) for r in range(REPEATS+1)]
        table_all[m]=rows[0]
        # 'order' is independent of timing, never use a best repeat.
        issue=any(t["diverged"] for t in rows[0]["runs"] if t["grid"]>=MEASURE)
        passed=not issue and rows[0]["order"]>=.8
        if passed!=data["checks"][m]:
            raise ValueError("upstream and local refinement gates differ")
        c=[]
        for r,info in enumerate(rows):
            state,time=point(info)
            formal=data["cost"][r][m]
            if (state!=formal["state"] or (time is not None and
                    not math.isclose(time,formal["seconds"],rel_tol=1.e-12))):
                raise ValueError("scoreboard mismatch")
            c.append(time)
            detail.append(dict(solver=m,repeat=r,state=state,seconds=time))
        costs[m]=np.array(c[1:]) if all(v is not None for v in c) else None
        warm=costs[m]
        summary.append(dict(solver=m,passed=passed,order=rows[0]["order"],error=rows[0]["error"],
                    status=state,cost_s=c[0],warm_median_s=None if warm is None else np.median(warm),
                    low_s=None if warm is None else warm.min(),high_s=None if warm is None else warm.max()))
        for q in rows[0]["runs"]:
            n=q["grid"]
            totals=np.array([sum(timing(lookup[m,n,s,r] for s in SEEDS)) for r in range(1,REPEATS+1)])
            elapsed[m,n]=totals
            calls,pad,norm,io=transforms(n,m)
            items=dict(solver=m,grid=n,steps=round(END/step_size(n)),rhs=calls,quadrature=pad,
                       core_fft=norm,with_io_fft=io,diverged=q["diverged"],
                       **{f"t{i}":e for i,e in enumerate(q["median_errors"],1)},
                       seconds_per_time=q["seconds_per_time"],
                       cold_three_s=sum(v["seconds"] for v in q["per_seed"]),
                       warm_three_s=np.median(totals),all_warm_seconds=totals.sum())
            grids.append(items)
            for v in q["per_seed"]:
                s=v["seed"]
                end.append(dict(solver=m,grid=n,seed=s,failed=bool(v["failure"]),
                                **{f"t{i}":e for i,e in enumerate(v["errors"],1)},
                                first_s=v["seconds"],warm_s=np.median(timing(
                                  lookup[m,n,s,r] for r in range(1,REPEATS+1)))))
    for m in names():
        if m in BASES:
            continue
        for base in (*BASES,"rk4","etd2","etd2_wide"):
            if base==m:
                continue
            for a,b in zip(table_all[m]["runs"],table_all[base]["runs"],strict=True):
                n=a["grid"]
                x,y=a["median_errors"][-1],b["median_errors"][-1]
                v=np.array([r["errors"][-1] for r in a["per_seed"]])
                w=np.array([r["errors"][-1] for r in b["per_seed"]])
                ratio,lo,hi=relative_times(elapsed[m,n],elapsed[base,n])
                left,right=(transforms(n,k)[2] for k in (m,base))
                extra=left/(10*round(END/step_size(n))) if base=="exponax" else None
                pairs.append(dict(solver=m,base=base,grid=n,candidate=x,reference=y,
                    improvement_pct=100*(1.-x/y),wins=int((v<w).sum()),losses=int((v>w).sum()),
                    min_gain=np.min(w-v),max_gain=np.max(w-v),wall_ratio=ratio,low=lo,high=hi,
                    core_ratio=left/right if right else None,vs_two_advections=extra))
    for k,values in zip(SHEETS,(end,grids,summary,pairs,detail),strict=True):
        save(out/(k+".csv"),values)
    dump(out/"metrics.json",table_all)
    ratios={}
    for base in BASES:
        if costs[base] is not None and costs[MAIN] is not None:
            t,x,y=relative_times(costs[MAIN],costs[base])
            ratios[base]=dict(warm_ratio=t,low=x,high=y)
    dump(out/"audit.json",dict(max_double_difference=worst,primary_cost_ratios=ratios,
         calls=len(lookup),repeats=REPEATS))
    print("synchronized predictions",len(lookup),"worst scoring difference",worst,flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("out",type=Path)
    emit(p.parse_args().out)
