"""Paired [25,50] statistics. Uses completed archives only; does not launch an integration."""
from pathlib import Path
from itertools import permutations
import argparse
import csv
import json
import math
import statistics as st

import numpy as np
from audit import HERE, DATA, SHORT, read, require, digest, verify, close

CPU = HERE.parent/"long_run"/"data"
GPU = HERE.parent/"case1_cuda"
STARTS = (0,9,19)
LES = ("ngm4","ngm6","visible","band")
METHODS = ("dns",*LES)
SCALARS = ("energy","enstrophy","e_hi","z_hi","flatness","tail3","max_abs")
PARTS = (("",1,65),("_1_32",1,33),("_33_64",33,65))
METRICS = [key+suffix for key in ("E","Z") for suffix,_,_ in PARTS]


def save(name,records):
    with (DATA/name).open("w",newline="") as f:
        w = csv.DictWriter(f,records[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def locate(frame,method):
    if method=="dns":
        return DATA/f"{frame:02d}-dns"
    cpu = CPU/f"{frame:02d}-{method}"
    gpu = GPU/f"long{frame:02d}"/f"frame_{frame:02d}"/cpu.name
    matches = [p for p in (cpu,gpu) if p.with_suffix(".json").is_file()]
    require(len(matches)==1,f"need exactly one archival path for {cpu.name}")
    chosen = matches[0]
    if chosen==gpu:
        manifest = read(gpu.parent/"complete.json")["files"]
        for item in (gpu.with_suffix(".json"),gpu.with_suffix(".npz"),gpu.parent/"input.json"):
            require(digest(item)==manifest[item.name],"GPU manifest mismatch")
    return chosen


def les_sources():
    rows = []
    for j in STARTS:
        for method in LES:
            p = locate(j,method)
            info = read(p.with_suffix(".json"))
            rows.append(dict(frame=j,method=method,path=str(p.relative_to(HERE.parent)),
                             backend=info.get("backend","cpu-fftw"),status=info["status"],
                             initial_field_id=info["trace"][0]["field_id"],
                             json_sha256=digest(p.with_suffix(".json")),
                             spectrum_sha256=digest(p.with_suffix(".npz"))))
    return rows


def checked_series(frame,method):
    p = locate(frame,method)
    info = read(p.with_suffix(".json"))
    if method=="dns":
        verify(p.name)
    gap = 2000 if method=="dns" else 500
    require(info["frame"]==frame and info["method"]==method and
            info["steps"]==200*gap and info["gap"]==gap and info["dt"]==.25/gap,
            f"sampling or configuration mismatch {p.name}")
    require(digest(p.with_suffix(".npz"))==info["spectra_sha256"],"spectrum identity")
    with np.load(p.with_suffix(".npz"),allow_pickle=False) as f:
        x = f["spectra"]
    samples = info["trace"]
    require(x.shape==(len(samples),2,92) and np.isfinite(x).all() and x.min()>=0., "shell shape")
    short = SHORT/"holdout"/f"frame_{frame:02d}"
    initial = read(short/"input.json")
    require(samples[0]["field_id"]==initial["w0_id"], "paired initial state mismatch")
    part = "dns" if method=="dns" else method+"_main"
    short_trace = read(short/(part+".json"))["trace"]
    for i,r in enumerate(samples):
        require(r["step"]==gap*i and r["t"]==.25*i, "time misalignment")
        for j,(k,tail) in enumerate((("energy","e_hi"),("enstrophy","z_hi"))):
            close(math.fsum(x[i,j]),r["filtered"][k],"total")
            close(math.fsum(x[i,j,33:])/math.fsum(x[i,j]),r["filtered"][tail],"high fraction")
        if i<=1:
            check = short_trace[0 if i==0 else -1]["shell"]
            for k,s in zip(("E","Z"),x[i],strict=True):
                require(max(abs(v-check[k+str(t)]) for t,v in enumerate(s))<1e-11,
                        f"trajectory {p.name} does not match short archive")
    status = dict(frame=frame,method=method,backend=info.get("backend","cpu-fftw"),
                  status=info["status"],n=len(samples),last_t=samples[-1]["t"],
                  initial_field_id=samples[0]["field_id"],attempted=info["attempted"])
    if info["status"]!="complete":
        return status,None,None
    require(info["attempted"]==info["steps"] and len(samples)==201,"incomplete path")
    obs = np.array([[r["filtered"][key] for key in SCALARS] for r in samples])
    require(np.all(np.isfinite(obs)) and not (obs[:,:2]>100*obs[0,:2]).any(),"unstable values")
    return status,average(x[100:]),average(obs[100:])


def average(x):
    require(len(x)==101,"expected 101 samples")
    return np.trapezoid(x,axis=0)/100


def distances(x,y):
    result = {}
    for key,layer in (("E",0),("Z",1)):
        for suffix,a,b in PARTS:
            prediction = x[layer,a:b]
            truth = y[layer,a:b]
            result[key+suffix] = float(np.linalg.norm(prediction-truth)/np.linalg.norm(truth))
    return result


def stock():
    inventory = les_sources()
    for r in inventory:
        checked_series(r["frame"],r["method"])
    registry = DATA/"les_sources.json"
    if registry.exists():
        require(read(registry)==inventory,"a prior LES trajectory has changed")
    else:
        registry.write_text(json.dumps(inventory,indent=2)+"\n")
    print("LES source hashes and paired starting fields verified",len(inventory),flush=True)


def aggregate(spectra,frames):
    mean = {m:np.mean([spectra[i,m] for i in frames],axis=0) for m in METHODS}
    pooled = {m:distances(mean[m],mean["dns"]) for m in LES}
    each = {(i,m):distances(spectra[i,m],spectra[i,"dns"]) for m in LES for i in frames}
    paired = {m:{k:st.fmean(each[i,m][k] for i in frames) for k in METRICS} for m in LES}
    return mean,each,dict(mean_distance=paired,distance_of_means=pooled)


def compare():
    require(read(DATA/"les_sources.json")==les_sources(),"changed LES source hashes")
    records,spectra,observations = [],{},{}
    for j in STARTS:
        for method in METHODS:
            status,x,y = checked_series(j,method)
            records.append(status)
            spectra[j,method] = x
            observations[j,method] = y
    save("paths.csv",records)
    if any(r["status"]!="complete" for r in records):
        raise RuntimeError("failures recorded in paths.csv, no complete cohort for scoring")
    pooled,each,totals = aggregate(spectra,STARTS)
    windows,shells = [],[]
    for j in (*STARTS,"all"):
        for m in METHODS:
            if j=="all":
                x,y = pooled[m],pooled["dns"]
                obs = np.mean([observations[i,m] for i in STARTS],axis=0)
            else:
                x,y,obs = spectra[j,m],spectra[j,"dns"],observations[j,m]
            windows.append(dict(frame=j,method=m,**dict(zip(SCALARS,obs,strict=True)),**distances(x,y)))
            shells.extend(dict(frame=j,method=m,shell=k,E=e,Z=z) for k,(e,z) in enumerate(x.T))
    # Cross-check all LES scalar means against the earlier initial-distribution audit.
    previous = {(r["frame"],r["method"]):r for r in
                csv.DictReader((CPU/"means.csv").read_text().splitlines())}
    for entry in windows:
        m = entry["method"]
        if m in LES:
            before = previous[str(entry["frame"]),m]
            for key in SCALARS:
                close(entry[key],float(before[key]), "prior LES summary disagrees")
    save("window.csv",windows)
    save("window_spectra.csv",shells)
    result = [dict(aggregation=kind,method=m,**scores[m])
              for kind,scores in totals.items() for m in LES]
    save("distances.csv",result)
    pairs = []
    for m in LES[:-1]:
        for key in METRICS:
            delta = [each[j,"band"][key]-each[j,m][key] for j in STARTS]
            pairs.append(dict(baseline=m,metric=key,**{f"frame_{i:02d}":v
                               for i,v in zip(STARTS,delta,strict=True)},
                              mean=st.fmean(delta),median=st.median(delta),
                              wins=sum(x<0 for x in delta),ties=delta.count(0),
                              losses=sum(x>0 for x in delta),
                              diff_pooled=totals["distance_of_means"]["band"][key]-
                                          totals["distance_of_means"][m][key]))
    save("paired.csv",pairs)
    leave_one_out = []
    for j in STARTS:
        remaining = tuple(k for k in STARTS if k!=j)
        summaries = aggregate(spectra,remaining)[2]
        for kind,values in summaries.items():
            for m,row in values.items():
                leave_one_out.append(dict(omit=j,aggregation=kind,method=m,**row))
    save("leave_one_out.csv",leave_one_out)
    variability = [dict(frame=j,reference=k,**distances(spectra[j,"dns"],spectra[k,"dns"]))
                   for j,k in permutations(STARTS,2)]
    variability.extend(dict(frame=j,reference="all",**distances(spectra[j,"dns"],pooled["dns"]))
                       for j in STARTS)
    save("dns_spread.csv",variability)
    for row in result:
        print(row["aggregation"],row["method"],row["E"],row["Z"])


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check-les",action="store_true",help="verify LES sources only")
    args = p.parse_args()
    if args.check_les:
        stock()
    else:
        compare()
