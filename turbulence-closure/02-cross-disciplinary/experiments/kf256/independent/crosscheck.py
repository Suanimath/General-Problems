"""Compare the independent audit to the five GPU short-window scoring tables.

Run only after audit.py. The field computations are repeated via the same
independent CPU functions for all 6,036 horizons. No solver / mainline scorer
is imported. The expected short-window scores are not used to set parameters.
"""
import csv
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np

from sealed import (ALL, DATA, HERE, ORIGINS, SETS, check_schedule, digest,
                    load_manifests, require, unique)
from fields_cpu import Grid,forecasts,source_windows

ORIGINAL = "3f887f7fa52facbd8b198364821ea9a28bae27741d4d3570437ee011eda1fc4b"
INPUTS = ("horizons.csv","short_summary.csv","short_pairs.csv",
          "short_budget.csv","refinement.csv")
RENAME = dict(correlation="cc",spectrum_E="spec_E",spectrum_Z="spec_Z",
              window_E="mean_E",window_Z="mean_Z")
checks = defaultdict(lambda:dict(count=0,max_abs=0.))


def same(label,a,b):
    if isinstance(a,str):
        require(str(a)==str(b),(label,a,b))
        difference = 0.
    else:
        difference = abs(float(a)-float(b))
        tol = 0. if isinstance(a,int) else 2.e-12+2.e-13*abs(float(a))
        require(difference<=tol,(label,a,b,difference))
    stats = checks[label]
    stats["max_abs"] = max(difference,stats["max_abs"])
    stats["count"] += 1


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def compare_budget(items):
    main = unique(read(DATA/"short_budget.csv"),lambda r:(int(r["n"]),int(r["steps"]),r["model"]))
    require(len(main)==len(items),"budget count")
    for b in items:
        actual = main[b["n"],b["k"],b["method"]]
        for t in ("wall_s","device_s","fft_units"):
            for suffix in ("","_ratio","_median_ratio"):
                col = t+suffix
                same("budget_"+col,b[col],actual[col])
        same("budget_pass",str(b["in_budget"]),actual["under_ngm6"])
        same("failure_count",b["failed"],actual["failures"])
        same("blocks",b["blocks"],actual["blocks"])
        same("starts",60 if b["k"]==190 else 6,actual["starts"])
        same("batch",30 if b["k"]==190 else 3,actual["batch"])


def compare_halving():
    key = lambda r:(r["origin"],r["trajectory"],r["model"])
    main = unique(read(DATA/"refinement.csv"),key)
    rows = read(HERE/"halving.csv")
    require(len(main)==len(rows)==36,"step halving count")
    for s in rows:
        row = main[key(s)]
        same("refine_completed","True",row["complete"])
        for c,d in (("e190","coarse"),("e380","fine"),("solution_diff_over_fine","difference")):
            same("refine_"+d,float(s[c]),row[d])
    return {m:dict(
        max_abs_change=max(abs(float(r["change"])) for r in rows if r["model"]==m),
        max_relative_solution_diff=max(float(r["solution_diff_over_fine"])
                                       for r in rows if r["model"]==m))
            for m in sorted({r["model"] for r in rows})}


def member_verification(work,run,entries):
    fine,raw_ids = source_windows(work/"kf"/"v_vort_test.npy",run)
    cache = work/"short-kf-cache"
    key = lambda r:(int(r["n"]),int(r["steps"]),r["model"],int(r["origin"]),
                     int(r["trajectory"]),int(r["h"]))
    main = unique(read(DATA/"horizons.csv"),key)
    require(len(main)==6036,"missing horizon rows")
    scores = {}
    for n,k,methods,ids,length in SETS:
        grid = Grid(n)
        for oi,start in enumerate(ORIGINS):
            target = grid.reference(fine[start][list(ids),:length+1])
            for m in methods:
                data = forecasts(cache,n,k,start,m,ids,length,entries,raw_ids)
                series,window,*_ = grid.score(data,target)
                for h in range(1,length+1):
                    current = {s:v[:,h] for s,v in series.items()}
                    if h==length:
                        current.update(window)
                    for i in ids:
                        same("horizon_failure",0,main[n,k,m,start,i,h]["failed_step"])
                    for col,vals in current.items():
                        tag = RENAME.get(col,col)
                        for i,value in zip(ids,vals,strict=True):
                            same("horizon_"+tag,value,main[n,k,m,start,i,h][tag])
                        scores[n,k,m,h,tag,oi] = vals
    return scores


def vector(scores,n,k,m,h,tag):
    return (scores[n,k,m,h,tag,0]+scores[n,k,m,h,tag,1])/2


def compare_summary(scores):
    key = lambda r:(int(r["n"]),int(r["steps"]),r["model"],int(r["h"]),r["metric"])
    rows = unique(read(DATA/"short_summary.csv"),key)
    require(len(rows)==len(scores)//2==582,"summary count")
    for (n,k,m,h,tag),s in rows.items():
        same("summary_failure",0,s["failures"])
        for oi in range(2):
            same("summary_"+tag,scores[n,k,m,h,tag,oi].mean(),s[("t0","t250")[oi]])
        same("summary_"+tag,vector(scores,n,k,m,h,tag).mean(),s["mean"])
    original = read(HERE/"means.csv")
    for r in original:
        actual = rows[int(r["n"]),190,r["model"],1,"vorticity"]
        for field in ("mean","t0","t250"):
            same("primary_summary",float(r[field]),actual[field])
    for r in read(HERE/"first.csv"):
        n,oi,i = int(r["n"]),ORIGINS.index(int(r["origin"])),int(r["trajectory"])
        for m in ALL:
            same("primary_member",float(r[m]),scores[n,190,m,1,"vorticity",oi][i])


def compare_pairs(scores):
    rows = unique(read(DATA/"short_pairs.csv"),
                  lambda r:(int(r["n"]),int(r["steps"]),r["model"],r["base"],
                            int(r["h"]),r["metric"]))
    require(len(rows)==1493,"pairs count")
    original = unique(read(HERE/"paired.csv"),lambda r:(int(r["n"]),r["model"],r["base"]))
    boot = defaultdict(list)
    for (n,k,m,b,h,tag),row in rows.items():
        a = vector(scores,n,k,m,h,tag)
        c = vector(scores,n,k,b,h,tag)
        d = a-c if tag=="cc" else c-a
        for name,val in dict(candidate=a.mean(),reference=c.mean(),gain=d.mean(),
                             minimum=d.min(),maximum=d.max(),n_pairs=len(d),
                             wins=int(np.sum(d>0)),losses=int(np.sum(d<0)),
                             ties=int(np.sum(d==0))).items():
            same("pairs_"+name,val,row[name])
        if tag=="cc":
            same("cc_reduction","",row["reduction_pct"])
        else:
            same("pairs_pct",100*d.mean()/c.mean(),row["reduction_pct"])
        if tag=="vorticity" and k==190 and h==1:
            for col,field in (("gain","gain"),("gain_lo","low"),("gain_hi","high")):
                same("primary_pair",float(original[n,m,b][col]),row[field])
        boot[len(d)].append((d,row))
    for size,group in boot.items():
        sample = np.random.default_rng(251226).integers(size,size=(50000,size))
        counts = np.bincount((sample+size*np.arange(50000)[:,None]).ravel(),
                             minlength=size*50000).reshape(-1,size)
        for j in range(0,len(group),24):
            part = group[j:j+24]
            gain = np.stack([q for q,r in part])
            bounds = np.quantile((gain@counts.T)/size,[.025,.975],axis=1)
            for (_,row),interval in zip(part,bounds.T,strict=True):
                same("pairs_interval",interval[0],row["low"])
                same("pairs_interval",interval[1],row["high"])


def main(work):
    stamp,run,setup,tracks,timings = load_manifests()
    entries,budget = check_schedule(run,setup,tracks,timings)
    report = json.loads((HERE/"audit.json").read_text())
    require(stamp==report["manifest"],"forecast seal differs from independent audit")
    for path,expected in report["arrays"].items():
        require(digest((HERE/path).read_bytes())==expected,"modified independent file")
    audit_stamp = digest((HERE/"audit.json").read_bytes())
    files = {s:digest((DATA/s).read_bytes()) for s in INPUTS}
    compare_budget(budget)
    finer = compare_halving()
    print("budget and refinements verified",flush=True)
    scores = member_verification(work,run,entries)
    compare_summary(scores)
    print("all independent horizon values and summaries compared",flush=True)
    compare_pairs(scores)
    require(all(digest((DATA/s).read_bytes())==files[s] for s in files),"mainline scores changed")
    out = dict(audit_sha256=audit_stamp,original_outputs_match=(audit_stamp==ORIGINAL),
               mainline=files,max_refinement=finer,checks=checks)
    (HERE/"crosscheck.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print("cross-check complete",sum(r["count"] for r in checks.values()))


if __name__=="__main__":
    main(Path(os.environ["work"]))
