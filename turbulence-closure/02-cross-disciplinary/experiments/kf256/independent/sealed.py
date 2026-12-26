"""Strict audit of the sealed short-run manifest, schedule, costs and track logs.

CPU-only. This file does not import any simulation or mainline scoring module.
"""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from collections import defaultdict

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent/"data"
SEALED = ("run.json","short_setup.csv","short_tracks.csv","short_times.csv")
BASE = ("bare","ngm4","ngm6","visible","band","aligned")
ALL = BASE+("fast","line","balance","jh")
ORIGINS = (0,250)
REFINED = (0,14,29)
SETS = ((64,190,ALL,tuple(range(30)),5),
        (32,190,ALL,tuple(range(30)),5),
        (64,380,BASE,REFINED,1))
H = 570*math.pi/(256*7)


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def load_manifests(folder=DATA):
    """Read metadata only. Validate all four digests before parsing any CSV."""
    seal = (folder/"predictions.json").read_bytes()
    hashes = json.loads(seal)
    require(set(hashes)==set(SEALED), "unexpected or incomplete predictions.json")
    payload = {s:(folder/s).read_bytes() for s in SEALED}
    for name,blob in payload.items():
        require(digest(blob)==hashes[name],f"SHA-256 mismatch for {name}")
    run = json.loads(payload[SEALED[0]])
    csvs = [list(csv.DictReader(io.StringIO(payload[s].decode()))) for s in SEALED[1:]]
    return digest(seal), run, *csvs


def unique(rows,key):
    d = {key(r):r for r in rows}
    require(len(d)==len(rows),"duplicate metadata key")
    return d


def fft_step(n,method):
    relative = (25./24.)**2 * math.log(25*n/16)/math.log(3*n/2)
    return dict(bare=25.,ngm4=75.,ngm6=95.,visible=25.,band=55*relative,
                aligned=55*relative,fast=29*relative,line=29.,balance=25.,jh=25.)[method]


def money(records, failures, setups):
    output = []
    for n,k,methods,_,length in SETS:
        denom = records[n,k,"ngm6"]
        for m in methods:
            costs = records[n,k,m]
            row = dict(n=n,k=k,method=m,blocks=len(costs),failed=failures[n,k,m])
            for name,i in (("fft_units",0),("device_s",1),("wall_s",2)):
                ratios = [a[i]/b[i] for a,b in zip(costs,denom,strict=True)]
                row[name] = math.fsum(a[i] for a in costs)
                row[name+"_ratio"] = row[name]/math.fsum(a[i] for a in denom)
                row[name+"_median_ratio"] = float(np.median(ratios))
            require(len(costs)==2*length,"wrong count for matched timing groups")
            row["in_budget"] = not row["failed"] and all(
                row[s+"_ratio"]<=1. for s in ("fft_units","device_s","wall_s"))
            row["setup_s_excluded"] = float(setups[n,k,m]["setup_s"])
            output.append(row)
    return output


def check_schedule(run, setup, tracks, timings):
    require(run["file"]=="v_vort_test.npy" and run["api"]=="Zenodo 14801580","source")
    require(run["machine"]["precision"]=="float64/complex128","precision")
    require(math.isclose(run["interval"],H,rel_tol=2.e-15),"interval")
    require(run["origins"]==list(ORIGINS) and run["seed"]==630000,"origins or seed")
    require(run["blocks"]==[[n,k] for n,k,*_ in SETS],"grid/steps")
    setups = unique(setup,lambda r:(int(r["n"]),int(r["steps"]),r["model"]))
    entries = unique(tracks,lambda r:(int(r["n"]),int(r["steps"]),int(r["origin"]),
                                      r["model"],int(r["trajectory"])))
    require(len(setups)==26 and len(entries)==1236 and len(timings)==212,
            "incorrect setup, trajectory or timing counts")
    records,failures = defaultdict(list),defaultdict(int)
    position = 0
    for n,k,methods,ids,length in SETS:
        for m in methods:
            a = setups[n,k,m]
            require(int(a["batch"])==len(ids) and float(a["setup_s"])>0 and
                    int(a["buffer_bytes"])>0,("setup",a))
        for oi,origin in enumerate(ORIGINS):
            for m in methods:
                for i in ids:
                    item = entries[n,k,origin,m,i]
                    fail = int(item["failed_step"])
                    done = int(item["steps_done"])
                    require(int(item["frames"])==length and 0<=fail<=k*length and
                            done==(fail or k*length),("step records",m,i,origin))
                    peak,scale,gap = map(float,(item["peak"],item["min_factor"],item["gap"]))
                    require(all(map(math.isfinite,(peak,scale,gap))) and
                            0<=int(item["rescales"])<=done and 0<scale<=1. and
                            0<=int(item["capped_stages"])<=5*done,("monitor",m,i,origin))
                    if fail:
                        failures[n,k,m]+=1
                    else:
                        require(0<=peak<=1.e4,("unflagged spectral peak",m,i,origin))
            for t in range(length):
                seed = 630000+1000*n+2*t+oi+500*int(k==380)
                expected = np.random.default_rng(seed).permutation(methods)
                for slot,method in enumerate(expected):
                    row = timings[position]
                    position+=1
                    order = tuple(int(row[s]) for s in ("n","steps","origin","t","slot","batch"))
                    require(order==(n,k,origin,t+1,slot,len(ids)) and row["model"]==method,
                            ("wrong schedule",position,order,method))
                    require(math.isclose(float(row["dt"]),H/k,rel_tol=2.e-15),"wrong timestep")
                    fft = k*len(ids)*fft_step(n,method)
                    require(math.isclose(float(row["fft_units"]),fft,rel_tol=1.e-13),
                            ("count discrepancy",method,fft))
                    d,w = float(row["device_s"]),float(row["wall_s"])
                    require(0<d<math.inf and 0<w<math.inf,("nonpositive timing",position))
                    records[n,k,str(method)].append((fft,d,w))
    return entries,money(records,failures,setups)


def source_check(run):
    # Record live source changes separately. Sealed metadata remain immutable.
    root = HERE.parents[1]
    mismatches = []
    for name,expected in run["code"].items():
        filename = (root/"climate"/"cuda"/name).resolve()
        require(filename.is_relative_to(root) and filename.suffix in (".py",".cu",".md"),
                "out-of-scope path in source record")
        if not filename.exists() or digest(filename.read_bytes())!=expected:
            mismatches.append(name)
    return mismatches


def save(name, rows):
    path = HERE/name
    tmp = path.with_suffix(".tmp")
    with tmp.open("w",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


if __name__=="__main__":
    stamp,run,setup,tracks,times = load_manifests()
    entries,budget = check_schedule(run,setup,tracks,times)
    print("sealed",stamp,"monitor rows",len(entries),
          "failures",sum(row["failed"] for row in budget),
          "source mismatches",source_check(run))
