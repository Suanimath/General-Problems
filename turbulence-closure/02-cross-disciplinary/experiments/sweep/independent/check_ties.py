"""Locate exact duplicate time vectors, without relying on floating point tolerance."""
import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
from sweep_contract import (HERE, PROJECT, array_id, ensure, registration, rows, sha)


def details(work,results=PROJECT/"results"):
    key = "pressure"
    w, _, _ = registration(key)
    out = results/key
    clock = rows(out/"times.csv")
    def pull(tag):
        checks = {int(r["block"]):r["reduced"] for r in clock if r["tag"] == tag}
        seq = []
        for i in range(len(w.chunks())):
            part = work/"sweep-cache"/key/f"{tag}-{i:03d}.npz"
            ensure(sha(part) == checks[i],"unexpected block contents")
            with np.load(part, allow_pickle=False) as z:
                seq.append(z["moments"])
                ok = z["alive"][-1].astype(bool)
        values = np.concatenate(seq)[w.burn-1:]
        ensure(len(values) == w.horizon-w.burn+1,"incorrect length")
        vec = np.ones(len(values))
        vec[[0,-1]] = .5
        estimates = np.tensordot(vec,values[:,ok],axes=1)/(len(values)-1)
        return {j+w.first:(values[:,j],v) for j,v in zip(np.flatnonzero(ok),estimates,strict=True)}
    cases = {}
    for tag in ("edge","two"):
        x,y = pull(tag),pull(tag+"_plain")
        subjects = sorted(set(x)&set(y))
        exact, examples = [], []
        for idx in subjects:
            a,u = x[idx]
            b,v = y[idx]
            ensure(a.tobytes()==b.tobytes(),"the two series differ")
            exact.append(array_id(a))
            if u[4]!=v[4]:
                q = [Fraction.from_float(float(r)) for r in a[:,4]]
                value = (sum(q)-(q[0]+q[-1])/2)/(len(q)-1)
                examples.append(dict(trajectory=int(idx),rounded=float(value),exact=str(value),
                                     left=float(u[4]),right=float(v[4]),
                                     ulps=abs(float((u[4]-v[4])/np.spacing(u[4])))))
        cases[tag] = dict(common=len(subjects),samples=len(a),channels=a.shape[1],
                          digests=exact,unequal_batched_reductions=examples)
    return cases


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--work",required=True,type=Path)
    p.add_argument("--results",default=PROJECT/"results",type=Path)
    cases=details(**vars(p.parse_args()))
    print(json.dumps(cases,indent=2,sort_keys=True,allow_nan=False))
