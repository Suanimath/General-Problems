"""Summarize completed symmetry checks without loading the DNS."""
import argparse
from pathlib import Path
import numpy as np
from single_frame import NAMES,SHIFTS,summarize
from summarize import read,col,save


def summary(folder):
    summarize(folder)
    pre=[r for c in range(1,5) for r in read(folder/f"case{c}_shifts.csv")]
    ranges=[]
    for method in NAMES:
        for kind in (1,0):
            x=[r for r in pre if r["model"]==method and int(r["whole"])==kind]
            if len(x)!=(12 if kind else 4):
                raise ValueError("missing shifts")
            stats=dict(model=method,integer=kind,observations=len(x))
            for k in ("ring","total","sgs"):
                a=col(x,k)
                if not np.isfinite(a).all() or (
                        (method=="aligned" or (method=="twice" and kind)) and max(a)>1.e-9):
                    raise ArithmeticError((method,k,"equivariance"))
                stats.update({k+"_max":a.max(),k+"_mean":a.mean()})
            ranges.append(stats)
    save(folder/"shift_summary.csv",ranges)


def online(folder):
    records=[r for i in range(20) for r in read(folder/f"online{i:02d}.csv")]
    def group(m):
        sub=[r for r in records if r["method"]==m]
        if [int(r["frame"]) for r in sub]!=list(range(20)):
            raise ValueError("missing or reordered records")
        return sub
    for i in range(20):
        starts=[r["start"] for r in records if int(r["frame"])==i]
        if len(starts)!=3 or len(set(starts))!=1:
            raise ValueError("unmatched initial states")
    stats=[]
    ref=group("band")
    for name in NAMES:
        x=group(name)
        success=sum(r["status"]=="complete" for r in x)
        want=success==20 and all(r["status"]=="complete" for r in ref)
        cpu=[r for r in x if r.get("cpu_s")]
        gpu=[r for r in x if r.get("gpu_s")]
        if len(cpu)+len(gpu)!=20:
            raise ValueError("each frame must report one timing backend")
        def median(rows,key):
            return np.median(col(rows,key)) if rows else None
        row=dict(method=name,frames=len(x),complete=success,shift=x[0]["shifted_rel"],
                 shifted_status=x[0]["shifted_status"],min_taper=min(col(x,"min_taper")),
                 max_excess=max(col(x,"max_excess")),nominal_500=500*float(x[0]["ffts"]),
                 n_cpu=len(cpu),n_gpu=len(gpu),median_cpu=median(cpu,"cpu_s"),
                 median_wall_cpu=median(cpu,"wall_s"),median_gpu=median(gpu,"gpu_s"),
                 median_wall_gpu=median(gpu,"wall_s"))
        for k in ("mean_E","mean_Z","velocity","vorticity"):
            row[k]=col(x,k).mean() if want else None
            row[k+"_wins"]=int(np.sum(col(x,k)<col(ref,k))) if want else None
            row[k+"_vs_band"]=row[k]/col(ref,k).mean() if want else None
        stats.append(row)
    save(folder/"forecast.csv",stats)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    a=p.parse_args()
    summary(a.folder)
    online(a.folder)
