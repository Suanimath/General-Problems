"""Use the original paired protocol unchanged, with a separately verified RK4 DNS."""
from itertools import permutations
import json
import statistics as st

import numpy as np

from inspect_records import (DATA, HERE, STARTS, LARGE, read, verify, compare_audit,
                             load_archive, digest, close, require)
from paired import (CPU, LES, METHODS, SCALARS, METRICS, checked_series,
                    les_sources, average, distances, aggregate)
from sensitivity import save, rows


def read_dns(j):
    name = f"{j:02d}-dns"
    verify(name)
    info,_,arrays = load_archive(name)
    trace = info["trace"]
    result = dict(frame=j,method="dns",backend=info["backend"],status=info["status"],
                  n=len(trace),last_t=trace[-1]["t"],initial_field_id=trace[0]["field_id"],
                  attempted=info["attempted"])
    if info["status"]!="complete":
        return result,None,None
    values = np.array([[r["filtered"][k] for k in SCALARS] for r in trace])
    require(values.shape==(201,len(SCALARS)) and np.isfinite(values).all(),"scalar shape")
    return result,average(arrays["spectra"][100:]),average(values[100:])


def collect():
    compare_audit()
    require(les_sources()==read(HERE.parent/"data"/"les_sources.json"),"LES predictions changed")
    paths,x,obs = [],{},{}
    for j in STARTS:
        origin = None
        for model in METHODS:
            r,a,b = read_dns(j) if model=="dns" else checked_series(j,model)
            if origin is None:
                origin = r["initial_field_id"]
            require(origin==r["initial_field_id"],"different initial fields")
            paths.append(r)
            x[j,model],obs[j,model] = a,b
    save(DATA/"paths.csv",paths)
    require(all(r["status"]=="complete" for r in paths),"incomplete cohort, no scores")
    return x,obs


def compare():
    x,obs = collect()
    pooled,each,totals = aggregate(x,STARTS)
    baselines = {(r["frame"],r["method"]):r for r in rows(CPU/"means.csv")}
    metrics,spectra = [],[]
    for j in (*STARTS,"all"):
        for method in METHODS:
            if j=="all":
                mean = pooled[method]
                ref = pooled["dns"]
                scalars = np.mean([obs[i,method] for i in STARTS],axis=0)
            else:
                mean,ref,scalars = x[j,method],x[j,"dns"],obs[j,method]
            if method in LES:
                for key,v in zip(SCALARS,scalars,strict=True):
                    close(v,float(baselines[str(j),method][key]),"unchanged long LES statistics")
            tags = dict(frame=j,method=method)
            metrics.append(dict(**tags,**dict(zip(SCALARS,scalars,strict=True)),**distances(mean,ref)))
            spectra.extend(dict(**tags,shell=k,E=e,Z=z) for k,(e,z) in enumerate(mean.T))
    save(DATA/"window.csv",metrics)
    save(DATA/"window_spectra.csv",spectra)
    summary = [dict(aggregation=kind,method=m,**scores[m])
               for kind,scores in totals.items() for m in LES]
    save(DATA/"distances.csv",summary)
    pairs = []
    for model in LES[:-1]:
        for k in METRICS:
            delta = [each[j,"band"][k]-each[j,model][k] for j in STARTS]
            pooled_score = totals["distance_of_means"]
            pairs.append(dict(baseline=model,metric=k,
                              **{f"frame_{j:02d}":v for j,v in zip(STARTS,delta,strict=True)},
                              mean=st.fmean(delta),median=st.median(delta),wins=sum(d<0 for d in delta),
                              ties=delta.count(0),losses=sum(d>0 for d in delta),
                              diff_pooled=pooled_score["band"][k]-pooled_score[model][k]))
    save(DATA/"paired.csv",pairs)
    leave = []
    for j in STARTS:
        remaining = tuple(k for k in STARTS if k!=j)
        for kind,scores in aggregate(x,remaining)[2].items():
            leave.extend(dict(omit=j,aggregation=kind,method=m,**scores[m]) for m in LES)
    save(DATA/"leave_one_out.csv",leave)
    spread = [dict(frame=j,reference=k,**distances(x[j,"dns"],x[k,"dns"]))
              for j,k in permutations(STARTS,2)]
    spread.extend(dict(frame=j,reference="all",**distances(x[j,"dns"],pooled["dns"])) for j in STARTS)
    save(DATA/"dns_spread.csv",spread)
    sources = ["long_scores.py","inspect_records.py","../audit.py","../paired.py","../PAIRED_PLAN.md",
               "../data/les_sources.json","sensitivity.py",*["data/"+name+".complete.json" for name in LARGE]]
    sources.extend("data/"+name+".csv" for name in
                   ("window","window_spectra","distances","paths","paired","leave_one_out","dns_spread"))
    manifest = {k:digest(HERE/k) for k in sources}
    (DATA/"long_sources.json").write_text(json.dumps(manifest,sort_keys=True,indent=2)+"\n")
    for row in summary:
        print(row["aggregation"],row["method"],row["E"],row["Z"])


if __name__=="__main__":
    compare()
