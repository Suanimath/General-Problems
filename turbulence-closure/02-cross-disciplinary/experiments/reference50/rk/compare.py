"""Recompute the six-time comparisons. The second member is the denominator."""
import argparse
import csv
import io
import os
from pathlib import Path

import numpy as np

from check import check_ab2
from common import (FRAMES, DT, Grid, DATA, require, get_input, get_state, previous, check_name,
                    check_paths, sha, publish, atomic, shells, array_hash, signature, SPEC)

PAIRS = (("rk4","rk4half"),("rk4","ab2"),("rk4","ab2half"),
         ("ab2","ab2half"),("ab2","rk4half"),("ab2half","rk4half"))


def save(name,rows):
    s = io.StringIO()
    out = csv.DictWriter(s,list(rows[0]),lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    atomic(DATA/name,lambda f:f.write(s.getvalue().encode()))


def field_rel(x,y,g):
    d = x-y
    return dict(omega=np.sqrt(g.dot(d,d)/g.dot(y,y)),
                velocity=np.sqrt(g.dot(d*g.iq,d)/g.dot(y*g.iq,y)))


def spectral_rel(x,y):
    return {key:np.linalg.norm(a[1:65]-b[1:65])/np.linalg.norm(b[1:65])
            for key,a,b in zip(("E","Z"),x,y,strict=True)}


def evaluate(work,refine,frame,g,native):
    initial,meta,base = get_input(work,frame)
    fine,ab2 = check_ab2(refine,meta["info"],base)
    states = dict(ab2=base,ab2half=fine)
    spectra,terminal,identities,starts = {},{},{},{}
    for method,dt in (("rk4",DT),("rk4half",DT/2)):
        name = check_name(frame,dt)
        paths = check_paths(work,name)
        log = previous(name,paths)
        require(log["signature"]==signature(dt) and log["validated"] and
                all(log[k]==v for k,v in ab2.items()) and
                log["original_reference_id"]==array_hash(base) and
                log["trace"][0]["native_id"]==array_hash(initial) and
                log["rhs"]==4*log["steps"] and log["dt"]==dt,
                "changed short-run source or missed validation")
        if frame==0:
            require(log["restart"]["exact"],"missing cold restart")
        states[method] = np.load(paths["filtered"],allow_pickle=False)
        terminal[method],_ = get_state(paths["state"],log)
        identities[method] = log["id"]
        starts[method] = log["started_utc"]
    for method,fields in states.items():
        require(np.array_equal(fields[0],base[0]) and fields.shape==(6,128,65),
                "different projected initial values")
        spectra[method] = np.stack([shells(g,f) for f in fields])
        if method[:2]=="rk":
            name = check_name(frame,DT if method=="rk4" else DT/2)
            with np.load(DATA/(name+".npz"),allow_pickle=False) as f:
                require(np.array_equal(f[SPEC[0]],spectra[method]),"filtered spectra mismatch")
                require(np.array_equal(f[SPEC[2]][-1],np.stack(shells(native,terminal[method]))),
                        "native spectra mismatch")
    rows,means = [],[]
    for a,b in PAIRS:
        tags = dict(frame=frame,numerator=a,denominator=b)
        for t in range(6):
            rows.append(dict(**tags,t=t/20,**field_rel(states[a][t],states[b][t],g),
                             **spectral_rel(spectra[a][t],spectra[b][t])))
        x,y = (np.trapezoid(spectra[k],axis=0)/5 for k in (a,b))
        means.append(dict(**tags,**spectral_rel(x,y)))
    native_d = field_rel(terminal["rk4"],terminal["rk4half"],native)
    summary = dict(frame=frame,records=identities,started_utc=starts,
                   field_ids={k:array_hash(v) for k,v in states.items()},native_final=native_d)
    return rows,means,summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work",type=Path,default=os.environ.get("work"),required="work" not in os.environ)
    p.add_argument("--refine",type=Path,required=True)
    args = p.parse_args()
    g,native = Grid(128),Grid(1024,filtered=False)
    rows,means,summaries = [],[],[]
    for frame in FRAMES:
        r,m,s = evaluate(args.work,args.refine,frame,g,native)
        rows.extend(r)
        means.extend(m)
        summaries.append(s)
    save("compare_times.csv",rows)
    save("compare_avg.csv",means)
    for a,b in PAIRS:
        print(a,b,"max omega velocity E Z",
              *(f"{max(r[k] for r in rows if r['numerator']==a and r['denominator']==b):.6g}"
                for k in ("omega","velocity","E","Z")))
    print("max native rel omega",max(s["native_final"]["omega"] for s in summaries))
    files = [DATA/"compare_times.csv",DATA/"compare_avg.csv"]
    files.extend(DATA/(check_name(i,h)+".complete.json") for i in FRAMES for h in (DT,DT/2))
    publish(DATA/"comparisons.json",dict(rows=summaries,source_sha256=sha(Path(__file__)),
                                         files={p.name:sha(p) for p in files}))


if __name__=="__main__":
    main()
