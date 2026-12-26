"""Reconcile two *completed* scorecards without accessing the original observations."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
AUDIT=HERE/"independent"
METRIC={"log_E":"log_E","rel_E":"d_E","rel_Z":"d_Z","velocity_H":"velocity1",
        "vorticity_H":"omega1","cc_H":"cc1","energy":"energy","enstrophy":"enstrophy",
        "palinstrophy":"palinstrophy","high_Z_fraction":"hi_Z","flatness":"flatness",
        "abs_peak":"peak"}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def table(root,name,*keys):
    with (root/(name+".csv")).open() as f:
        rows=list(csv.DictReader(f))
    d={tuple(r[k] for k in keys):r for r in rows}
    if not rows or len(d)!=len(rows):
        raise ValueError(("empty table or nonunique key",name))
    return d


def reconcile(key,root,ind):
    p=root/key
    a=ind/key
    manifest=json.loads((a/"checks.json").read_text())
    if (manifest["group"]!=key or manifest["sealed"]!=sha(p/"complete.json") or
            any(sha(a/f)!=h for f,h in manifest["outputs"].items())
            or any(sha(AUDIT/f)!=h for f,h in manifest["checks"].items())):
        raise ValueError("different experiment or derived record")
    n=json.loads((p/"run.json").read_text())["condition"]["n"]
    summary=table(p,"means","tag")
    prices=table(p,"cost","tag")
    runs=table(p,"tracks","tag","trajectory")
    tracks=table(a,"tracks","tag","trajectory")
    scores=table(p,"scores","tag","trajectory")
    models=table(a,"models","tag")
    raw=table(a,"reference","trajectory")
    if (set(models)!=set(prices) or set(runs)!=set(tracks) or len(tracks)!=30*len(models)
            or len(raw)!=30 or len(scores)!=30+len(tracks)):
        raise ValueError("model or sample mismatch")
    maximum=defaultdict(float)
    totals=Counter()
    def match(c,u,v):
        if u==v=="":
            return
        x,y=map(float,(u,v))
        if not math.isclose(x,y,rel_tol=5.e-12,abs_tol=2.e-12):
            raise ArithmeticError((key,c,x,y))
        maximum[c]=max(maximum[c],abs(x-y))
        totals[c]+=1
    for k,x in models.items():
        r=summary[k]
        for f,g in (("alive","successes"),("failed","failures"),("rescales","projections"),
                    ("min_factor","min_factor"),("capped_stages","capped"),("gap","bound_excess")):
            match("monitor",x[f],r[g])
        for f in ("wall_s","device_s","fft_units","setup_s","native"):
            match("cost",x[f],prices[k][f])
        match("cost",x["planned_s"],prices[k]["job_s"])
        for f,g in METRIC.items():
            match("means",x[f],r[g])
            if f in ("log_E","rel_E","rel_Z"):
                match("pooled",x["ensemble_"+f],r["pooled_"+g])
    for k,x in tracks.items():
        r=runs[k]
        if r["raw"]!=raw[(k[1],)]["raw"]:
            raise ArithmeticError("different public input")
        for f in ("steps_done","failed_step","peak","rescales","min_factor","capped_stages","gap"):
            match("status",x[f],r[f])
        for f,g in METRIC.items():
            match("trajectory",x[f],scores[k][g])
            if f+"_bias" in x:
                match("bias",x[f+"_bias"],scores[k][g+"_bias"])
    bins=table(a,"means","tag","trajectory")
    if len(bins)!=sum(int(q["alive"]) for q in models.values())+30:
        raise ArithmeticError("missing successful spectrum")
    with np.load(p/"statistics.npz",allow_pickle=False) as data:
        for (m,i),x in bins.items():
            t="public" if m=="reference" else m
            z=data[t+"_shells"][int(i)]
            for j in range(1,n//2+1):
                for f,u in zip(("E","Z"),z[:,j],strict=True):
                    match("spectra",u,x[f+str(j)])

    cross=table(a,"paired","candidate","comparator")
    survival=table(p,"survival","tag","base")
    estimates=table(p,"pairs","tag","base","metric")
    n_gain=0
    gaps=0
    for (ca,ba),x in survival.items():
        forward=(ca,ba) in cross
        v=cross[ca,ba] if forward else cross[ba,ca]
        sign=1 if forward else -1
        match("pair_status",x["common"],v["common"])
        match("pair_status",x["failure_gain"],sign*float(v["absolute_failure_reduction"]))
        match("pair_status",x["exact_two_sided"],v["exact_p"])
        ratios=[]
        for f in ("wall_s_ratio","device_s_ratio","fft_units_ratio"):
            q=float(v[f])**sign
            ratios.append(q)
            match("cost_ratio",x[f],q)
        if (x["within"]=="True")!=(max(ratios)<=1.):
            raise ArithmeticError("different budget decision")
        if int(x["common"])==0:
            if (ca,ba,"log_E") in estimates or v["log_E_gain"]:
                raise ArithmeticError("estimate without common completion")
            gaps+=1
            continue
        for f in ("log_E","rel_E","rel_Z"):
            y=estimates[ca,ba,METRIC[f]]
            match("gain",y["gain"],sign*float(v[f+"_gain"]))
            match("gain",y["candidate"],v[f+("_candidate" if forward else "_comparator")])
        y=estimates[ca,ba,"log_E"]
        for u,b in (("low","high"),("high","low")):
            match("interval",y[u],sign*float(v[(u if forward else b)+"_log_E"]))
        match("pair_status",y["wins"],v["wins" if forward else "losses"])
        n_gain+=1
    return dict(group=key,methods=len(models),tracks=len(runs),budget_checks=len(survival),
                paired=n_gain,without_common=gaps,counts=dict(totals),max_abs=dict(maximum),
                independent=sha(a/"checks.json"),proof=sha(Path(__file__)),
                main={name:sha(p/name) for name in
                      ("means.csv","scores.csv","cost.csv","survival.csv","pairs.csv",
                       "statistics.npz","complete.json")})


def main(keys,root,ind,dst):
    for name in keys:
        info=reconcile(name,root,ind)
        print(name,info["tracks"],info["paired"],info["without_common"],info["max_abs"])
        if dst:
            dst.mkdir(parents=True,exist_ok=True)
            (dst/(name+".json")).write_text(json.dumps(info,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("keys",nargs="+")
    p.add_argument("--root",type=Path,default=HERE/"results")
    p.add_argument("--ind",type=Path,default=AUDIT/"reports")
    p.add_argument("--dst",type=Path)
    main(**vars(p.parse_args()))
