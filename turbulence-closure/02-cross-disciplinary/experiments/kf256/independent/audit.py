"""Independent CPU-only short-run audit. Run before reading mainline scores."""
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np

from sealed import (ALL, BASE, DATA, HERE, ORIGINS, REFINED, SETS, check_schedule,
                    digest, load_manifests, require, save, source_check)
from fields_cpu import MD5,Grid,forecasts,norm,source_windows

SEED, DRAWS = 251226, 50000


def bootstrap(first):
    # Each row resamples 30 whole trajectories, after averaging the two origins.
    ids = np.random.default_rng(SEED).integers(0,30,size=(DRAWS,30))
    flat = ids+30*np.arange(DRAWS)[:,None]
    counts = np.bincount(flat.ravel(),minlength=DRAWS*30).reshape(DRAWS,30)
    weights = counts/30.
    means, comparisons = [], []
    for n in (64,32):
        all_x = np.column_stack([.5*(first[n,0,m]+first[n,250,m]) for m in ALL])
        avg = np.mean(all_x,axis=0)
        values = weights@all_x
        for i,m in enumerate(ALL):
            lo,hi = np.quantile(values[:,i],[.025,.975])
            means.append(dict(n=n,model=m,mean=avg[i],low=lo,high=hi,
                              t0=np.mean(first[n,0,m]),t250=np.mean(first[n,250,m])))
            for j,b in enumerate(ALL):
                if i==j:
                    continue
                paired = all_x[:,j]-all_x[:,i]
                change = values[:,j]-values[:,i]
                abs_ci = np.quantile(change,[.025,.975])
                rel_ci = np.quantile(change/values[:,j],[.025,.975])
                comparisons.append(dict(n=n,model=m,base=b,wins=int(np.sum(paired>0)),
                                        ties=int(np.sum(paired==0)),losses=int(np.sum(paired<0)),
                                        gain=avg[j]-avg[i],gain_lo=abs_ci[0],gain_hi=abs_ci[1],
                                        reduction=1-avg[i]/avg[j],lo=rel_ci[0],hi=rel_ci[1]))
    return means,comparisons


def run(work):
    stamp,runinfo,setup,tracks,timings = load_manifests()
    entries,budget = check_schedule(runinfo,setup,tracks,timings)
    failures = sum(r["failed"] for r in budget)
    require(failures==0,"failed trajectories detected; do not compute success-only statistics")
    source_changes = source_check(runinfo)
    print("seal verified",stamp,"metadata rows",len(entries),"failures",failures,flush=True)
    fine,raw_ids = source_windows(work/"kf"/"v_vort_test.npy",runinfo)
    cache = work/"short-kf-cache"
    first,saved,checks = {},{},defaultdict(float)
    aggregate,fine_step = [],[]
    for n,k,methods,ids,length in SETS:
        grid = Grid(n)
        for start in ORIGINS:
            truth = grid.reference(fine[start][list(ids),:length+1])
            for m in methods:
                data = forecasts(cache,n,k,start,m,ids,length,entries,raw_ids)
                series,window,tests,a1,scale = grid.score(data,truth)
                for tag,x in tests.items():
                    checks[tag] = max(checks[tag],x)
                if k==190:
                    first[n,start,m] = series["vorticity"][:,1]
                    if n==64 and m in BASE:
                        saved[start,m] = a1[list(REFINED)]
                    for t in range(1,length+1):
                        aggregate.append(dict(n=n,model=m,origin=start,t=t,
                                       **{s:v[:,t].mean() for s,v in series.items()},
                                       **{s:v.mean() if t==1 else "" for s,v in window.items()}))
                else:
                    delta = norm(a1-saved[start,m])
                    for r,i in enumerate(ids):
                        e190 = first[n,start,m][i]
                        e380 = series["vorticity"][r,1]
                        fine_step.append(dict(model=m,origin=start,trajectory=i,
                                       e190=e190,e380=e380,change=e380-e190,
                                       solution_diff_over_truth=delta[r]/scale[r],
                                       solution_diff_over_fine=delta[r]/norm(a1[r])))
        print("checked",n,k,"models",len(methods),flush=True)
    means,pairs = bootstrap(first)
    singles = [dict(n=n,origin=o,trajectory=i,**{m:first[n,o,m][i] for m in ALL})
               for n in (64,32) for o in ORIGINS for i in range(30)]
    require(digest((DATA/"predictions.json").read_bytes())==stamp,"seal changed")
    files = {"first.csv":singles,"means.csv":means,"paired.csv":pairs,"budget.csv":budget,
             "future.csv":aggregate,"halving.csv":fine_step}
    for name,rows in files.items():
        save(name,rows)
    result = dict(manifest=stamp,archive_md5=MD5,archive_sha256=runinfo["source"],
                  source_changes=source_changes,records=len(entries),
                  timings=len(timings),setups=len(setup),failures=failures,
                  raw_initials=len(raw_ids),frames_interpreted=6*len(raw_ids),
                  cache_files=sum(2*len(m) for n,k,m,*_ in SETS),
                  peak=max(float(r["peak"]) for r in tracks),**checks,
                  bootstrap_seed=SEED,bootstrap_draws=DRAWS,
                  arrays={s:digest((HERE/s).read_bytes()) for s in files})
    (HERE/"audit.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,indent=2))
    print(next(r for r in pairs if r["n"]==64 and r["model"]=="band" and r["base"]=="ngm6"))


if __name__=="__main__":
    run(Path(os.environ["work"]))
