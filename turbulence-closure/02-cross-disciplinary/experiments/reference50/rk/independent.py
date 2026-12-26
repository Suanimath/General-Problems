"""Standalone reanalysis of the 15 original archives. No solver or scoring imports."""
import csv
import hashlib

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT/"data"
EXPERIMENTS = ROOT.parent.parent
LES = ("ngm4","ngm6","visible","band")
METHODS = ("dns",*LES)
STARTS = (0,9,19)
OBSERVATIONS = ("energy","enstrophy","e_hi","z_hi","flatness","tail3","max_abs")
SUBSETS = (("",1,64),("_1_32",1,32),("_33_64",33,64))
WINDOWS = {"original":(100,200,1),"early":(100,150,1),"late":(150,200,1),
           "every_0.5":(100,200,2),"every_1":(100,200,4)}
TOL = 3e-12


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def ensure(condition,label):
    if not condition:
        raise ValueError(label)


def table(name,keys,size):
    with (OUTPUT/(name+".csv")).open(newline="") as f:
        rows = list(csv.DictReader(f))
    indexed = {tuple(r[k] for k in keys):r for r in rows}
    ensure(len(indexed)==len(rows)==size,name+" unexpected duplicates or missing rows")
    return indexed


def save(name,rows):
    with (OUTPUT/(name+".csv")).open("w",newline="") as f:
        w = csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


class Compare:
    def __init__(self):
        self.errors = {}
        self.count = 0

    def __call__(self,x,y,section):
        delta = abs(float(x)-float(y))
        self.count += 1
        self.errors[section] = max(self.errors.get(section,0.),delta)
        ensure(math.isclose(float(x),float(y),rel_tol=TOL,abs_tol=1e-13),
               f"{section} inconsistent {x} and {y}")


def trajectory(j,model,registry,check):
    folder = EXPERIMENTS/"rollout"/"holdout"/f"frame_{j:02d}"
    input_file = folder/"input.json"
    ensure(sha(input_file)==read(folder/"complete.json")["files"]["input.json"],"initial file")
    initial = read(input_file)
    if model=="dns":
        stem = OUTPUT/f"{j:02d}-dns"
        marker = read(stem.with_suffix(".complete.json"))
        for key in ("json","npz"):
            path = stem.with_suffix("."+key)
            ensure(sha(path)==marker["files"][path.name],"RK4 archive marker")
    else:
        src = registry[j,model]
        stem = EXPERIMENTS/src["path"]
        ensure(sha(stem.with_suffix(".json"))==src["json_sha256"] and
               sha(stem.with_suffix(".npz"))==src["spectrum_sha256"],"LES archive marker")
    p = stem.with_suffix(".npz")
    info = read(stem.with_suffix(".json"))
    rows = info["trace"]
    ensure(info["frame"]==j and info["method"]==model and info["spectra_sha256"]==sha(p),
           "trajectory identity")
    ensure(info["dt"]==.0005 and info["steps"]==info["attempted"]==100000 and info["gap"]==500
           and len(rows)==201 and info["status"]=="complete","incomplete 50 time units")
    ensure(rows[0]["field_id"]==initial["w0_id"],"different initial projection")
    if model=="dns":
        ensure(info["scheme"]=="RK4" and rows[0]["native_id"]==initial["info"]["spectrum_sha256"]
               and info["rhs"]==400000 and info["executed"]==100000,"different initial DNS or method")
    with np.load(p,allow_pickle=False) as f:
        x = f["spectra"]
    ensure(x.shape==(201,2,92) and np.all(np.isfinite(x)) and x.min()==0.
           and not x[:,:,0].any(),"invalid shell data")
    for i,r in enumerate(rows):
        ensure(r["step"]==500*i and r["t"]==i/4,"unaligned sampling times")
        for component,(key,tail) in enumerate((("energy","e_hi"),("enstrophy","z_hi"))):
            a = x[i,component]
            check(math.fsum(a),r["filtered"][key],"spectrum_total")
            check(math.fsum(a[33:])/math.fsum(a),r["filtered"][tail],"spectrum_share")
    scalars = np.array([[r["filtered"][k] for k in OBSERVATIONS] for r in rows])
    ensure(np.isfinite(scalars).all(),"nonfinite measurements")
    return x,scalars


def average(x,bounds):
    """Add each trapezoidal segment separately with compensated summation."""
    first,last,stride = bounds
    ensure(0<=first<last<len(x) and not (last-first)%stride,"invalid window")
    data = np.asarray(x)[first:last+1:stride]
    y = data.reshape(len(data),-1)
    count = len(data)-1
    return np.array([math.fsum(a+b for a,b in zip(col[:-1],col[1:]))/(2*count)
                     for col in y.T]).reshape(data.shape[1:])


def mean(values):
    data = np.stack(list(values))
    return np.array([math.fsum(line)/len(data) for line in data.reshape(len(data),-1).T]
                    ).reshape(data.shape[1:])


def distance(p,r):
    output = {}
    for i,k in enumerate(("E","Z")):
        for suffix,lo,hi in SUBSETS:
            ix = range(lo,hi+1)
            denominator = math.fsum(r[i,j]**2 for j in ix)
            numerator = math.fsum((p[i,j]-r[i,j])**2 for j in ix)
            output[k+suffix] = math.sqrt(numerator/denominator)
    return output


def aggregates(x,ids):
    grouped = {m:mean(x[j,m] for j in ids) for m in METHODS}
    each = {(j,m):distance(x[j,m],x[j,"dns"]) for j in ids for m in METHODS}
    result = {}
    for m in LES:
        result["distance_of_means",m] = distance(grouped[m],grouped["dns"])
        result["mean_distance",m] = {k:math.fsum(each[j,m][k] for j in ids)/len(ids)
                                     for k in each[ids[0],m]}
    return grouped,each,result


def compare_scores(x,obs,check):
    windows = table("window",("frame","method"),20)
    spectra = table("window_spectra",("frame","method","shell"),20*92)
    summary = table("distances",("aggregation","method"),8)
    paired = table("paired",("baseline","metric"),18)
    leave = table("leave_one_out",("omit","aggregation","method"),24)
    spread = table("dns_spread",("frame","reference"),9)
    pooled,each,scores = aggregates(x,STARTS)
    for j in (*STARTS,"all"):
        for m in METHODS:
            values = pooled[m] if j=="all" else x[j,m]
            scalar = mean(obs[t,m] for t in STARTS) if j=="all" else obs[j,m]
            target = pooled["dns"] if j=="all" else x[j,"dns"]
            row = windows[str(j),m]
            for k,v in zip(OBSERVATIONS,scalar,strict=True):
                check(v,row[k],"window_scalars")
            for k,v in distance(values,target).items():
                check(v,row[k],"window_distances")
            for i in range(92):
                for ix,k in enumerate(("E","Z")):
                    check(values[ix,i],spectra[str(j),m,str(i)][k],"window_spectra")
    for pair,s in scores.items():
        for k,v in s.items():
            check(v,summary[pair][k],"grouped")
    for (m,k),row in paired.items():
        d = [each[j,"band"][k]-each[j,m][k] for j in STARTS]
        for j,v in zip(STARTS,d,strict=True):
            check(v,row[f"frame_{j:02d}"],"paired")
        check(math.fsum(d)/3,row["mean"],"paired")
        check(sorted(d)[1],row["median"],"paired")
        for tag,pred in (("wins",lambda a:a<0),("ties",lambda a:a==0),("losses",lambda a:a>0)):
            ensure(int(row[tag])==sum(map(pred,d)),"paired signs")
        check(scores["distance_of_means","band"][k]-scores["distance_of_means",m][k],
              row["diff_pooled"],"paired")
    for j in STARTS:
        ids = tuple(i for i in STARTS if i!=j)
        for (kind,m),values in aggregates(x,ids)[2].items():
            for k,v in values.items():
                check(v,leave[str(j),kind,m][k],"leave_one_out")
        for ref in (*ids,"all"):
            target = pooled["dns"] if ref=="all" else x[ref,"dns"]
            for k,v in distance(x[j,"dns"],target).items():
                check(v,spread[str(j),str(ref)][k],"dns_spread")


def sensitivity(trajectories,check):
    details,groups = [],[]
    for name,bounds in WINDOWS.items():
        x = {k:average(t[0],bounds) for k,t in trajectories.items()}
        if name=="original":
            obs = {k:average(t[1],bounds) for k,t in trajectories.items()}
            compare_scores(x,obs,check)
        _,each,scores = aggregates(x,STARTS)
        first,last,stride = bounds
        tags = dict(window=name,start=first/4,end=last/4,gap=stride/4,rows=1+(last-first)//stride)
        for (j,m),v in each.items():
            if m in LES:
                details.append(dict(**tags,frame=j,method=m,E=v["E"],Z=v["Z"]))
        for (kind,m),v in scores.items():
            groups.append(dict(**tags,aggregation=kind,method=m,E=v["E"],Z=v["Z"]))
    return details,groups


def main():
    manifest = read(OUTPUT/"long_sources.json")
    ensure(all(sha(ROOT/k)==v for k,v in manifest.items()),"changed long comparison files")
    registry_path = ROOT.parent/"data"/"les_sources.json"
    registry = {(r["frame"],r["method"]):r for r in read(registry_path)}
    check = Compare()
    series = {(j,m):trajectory(j,m,registry,check) for j in STARTS for m in METHODS}
    details,groups = sensitivity(series,check)
    save("window_sensitivity",details)
    save("window_sensitivity_aggregate",groups)
    verified = dict(program_sha256=sha(Path(__file__)),plan=sha(ROOT/"LONG_CHECK.md"),
                    source_manifest=sha(OUTPUT/"long_sources.json"),trajectories=len(series),
                    snapshots=sum(len(pair[0]) for pair in series.values()),checks=check.count,
                    largest_abs_errors=check.errors,max_relative_tolerance=TOL,abs_tolerance=1e-13,
                    sensitivity_sha256={k:sha(OUTPUT/k) for k in
                                    ("window_sensitivity.csv","window_sensitivity_aggregate.csv")})
    (OUTPUT/"independent.json").write_text(json.dumps(verified,indent=2,allow_nan=False)+"\n")
    print(json.dumps(verified,indent=2))


if __name__=="__main__":
    main()
