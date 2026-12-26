"""Train the two square-layer models from authorized instantaneous snapshots only."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS",
            "BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

from argparse import ArgumentParser
import csv
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from ring_profile import HERE, METHODS, raw_bracket
sys.path.insert(0,str(HERE.parent))
from training import SHA, SIZES, samples
from profile_fit import MIN_BACK, check, coefficients
from transfer import PREFIX, allowed, jacobian, resize, save, square


def directional(w, truth, j):
    """Nine original moments by square normal and tangent, keeping W dot J."""
    k = len(w)//2
    normal,tangent,valid,weight,iq = square(len(w))
    def product(x,y):
        return weight*(x.real*y.real+x.imag*y.imag)
    missing = truth-j
    ww = product(w,w)
    dz = -product(w,missing)
    moments = (ww, ww*np.sqrt(ww.sum()), dz, iq*dz, product(missing,missing),
               product(j,j), product(j,missing), product(w,j), ww*np.sqrt((ww*iq).sum()/2))
    ids = (normal[valid]*k+tangent[valid])
    return np.stack([np.bincount(ids, weights=v[valid], minlength=k*k).reshape(k,k)
                     for v in moments])


def reduce_frame(w, truth, method):
    a = directional(w,truth,raw_bracket(w,method))
    # Two extra contractions are diagnostic only. They never enter coefficients().
    i,j = np.indices(a.shape[-2:])
    q = np.maximum(1,i*i+j*j)
    return np.vstack((a.sum(axis=-1),(a[[0,7]]/q).sum(axis=-1)))


def collect(states, start, stop):
    records = {(n,m):[] for n in SIZES for m in METHODS}
    began = perf_counter()
    h = hashlib.sha256()
    count = 0
    for i,raw in states:
        if i < start:
            continue
        if i != start+count or i >= stop:
            raise ValueError("Wrong frame index or length")
        h.update(memoryview(np.ascontiguousarray(raw)).cast("B"))
        fine = jacobian(raw,max(SIZES))
        for n in SIZES:
            w, jtrue = resize(raw,n), resize(fine,n)
            for name in METHODS:
                records[n,name].append(reduce_frame(w,jtrue,name))
        count += 1
        if count % 25 == 0 or i == stop-1:
            print(f"{i+1}/{stop} frames elapsed {perf_counter()-began:.2f}s", flush=True)
    if count != stop-start:
        raise ValueError("Incomplete training source")
    return {k:np.stack(v) for k,v in records.items()}, h.hexdigest()


def residuals(data, g, a):
    ww,_,dz,de,_,_,_,wj,_,ew,ej = data.transpose(1,0,2)
    true_Z = (dz-wj).sum(axis=1)
    fitted_Z = (a*ww-g*wj).sum(axis=1)
    true_E = (de-ej).sum(axis=1)
    fitted_E = (a*ew-g*ej).sum(axis=1)
    return dict(WJ_mean=wj.sum(axis=1).mean(), WJ_rms=np.sqrt(np.mean(wj.sum(axis=1)**2)),
                true_Z=true_Z.mean(), fitted_Z=fitted_Z.mean(),
                true_E=true_E.mean(), fitted_E=fitted_E.mean(),
                Z_rms=np.sqrt(np.mean((true_Z-fitted_Z)**2)),
                E_rms=np.sqrt(np.mean((true_E-fitted_E)**2)),
                at_floor=int((a==MIN_BACK).sum()), gain_low=int((g==.5).sum()),
                gain_high=int((g[1:]==1.).sum()))


def fit(data, tag):
    out, checks, diagnostics = [],[],[]
    mid = len(data)//2
    for label,left,right in (("early_to_late",data[:mid],data[mid:]),
                             ("late_to_early",data[mid:],data[:mid]),("same",data,data)):
        gain, extra = coefficients(left[:,:9].mean(axis=0),"joint")
        if gain[0] != 1 or extra[0] != 0:
            raise ArithmeticError("Unexpected DC calibration")
        result = check(right[:,:9].mean(axis=0),gain,extra)
        checks.append(dict(partition=label,method=tag,**result))
        diagnostics.append(dict(partition=label,method=tag,**residuals(right,gain,extra)))
        if label=="same":
            out.extend(dict(method=tag,normal=i,gain=float(v),extra=float(a))
                       for i,(v,a) in enumerate(zip(gain,extra,strict=True)))
    return out, checks, diagnostics


def main(dns, kf):
    with (HERE.parent/"fit"/"check.csv").open() as src:
        baseline = {(r["source"],int(r["n"]),r["partition"]):float(r["residual"])
                    for r in csv.DictReader(src) if r["method"]=="joint"}
    params,checks,details = [],[],[]
    provenance = {}
    for source, rows, start, stop, nu, source_id in (
        ("case1",samples(dns),0,100,1/20000,SHA),
        ("kf",allowed(kf),10,500,1/1000,PREFIX)):
        print(source, start, stop-1, flush=True)
        records, digest = collect(rows,start,stop)
        provenance[source] = dict(first=start,last=stop-1,nu=nu,archive=source_id,
                                  projected_input_sha256=digest)
        for (n,name),data in records.items():
            layers, tests, diagnostics = fit(data,name)
            params.extend(dict(source=source,n=n,**r) for r in layers)
            checks.extend(dict(source=source,n=n,**r) for r in tests)
            for r,d in zip(tests,diagnostics,strict=True):
                value = baseline[source,n,r["partition"]]
                details.append(dict(source=source,n=n,**d,vis_joint_residual=value,
                                    residual_reduction=1-r["residual"]/value))
            print(source,n,name,"early_to_late residual reduction",
                  round(details[-3]["residual_reduction"],6),"fit floor layers",
                  details[-1]["at_floor"],flush=True)
    for filename,values in (("layers",params),("check",checks),("diagnostics",details)):
        save(HERE/(filename+".csv"),values)
    (HERE/"training.json").write_text(json.dumps(provenance,indent=2)+"\n")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("dns",type=Path)
    p.add_argument("kf",type=Path)
    main(**vars(p.parse_args()))
