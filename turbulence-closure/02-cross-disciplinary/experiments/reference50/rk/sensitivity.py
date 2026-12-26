"""Swap the DNS prefix only, evaluating archived LES predictions under four references."""
import csv
import itertools
import json
import math
from statistics import fmean

import numpy as np

from inspect_records import (HERE, DATA, SHORT, STARTS, CHECKS, require, close, digest, read,
                             load_archive, verify, compare_audit)

REFINE = SHORT.parent/"refine"/"data"
HOLD = SHORT/"holdout"
REGIMES = ("main","work")
MODELS = ("ngm4","ngm6","visible","band")
REFERENCES = ("ab2","ab2half","rk4","rk4half")
WEIGHTS = np.array([1,2,2,2,2,1])/10
RANGES = (("1-64",1,65),("1-32",1,33),("33-64",33,65))
KEYS = ("E","Z")


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save(path,objects):
    with path.open("w",newline="") as f:
        w = csv.DictWriter(f,list(objects[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(objects)


def trajectory(p,files,initial_id):
    require(digest(p)==files[p.name],"changed trajectory")
    log = read(p)
    trace = log["trace"]
    require(log["status"]=="complete" and trace[0]["field_id"]==initial_id and
            np.allclose([r["t"] for r in trace],np.arange(6)/20,rtol=0,atol=1e-15),
            "changed cadence or initial state")
    return np.array([[[r["shell"][k+str(i)] for i in range(92)] for k in KEYS] for r in trace])


def collected(frame):
    folder = HOLD/f"frame_{frame:02d}"
    files = read(folder/"complete.json")["files"]
    require(digest(folder/"input.json")==files["input.json"],"input")
    initial_id = read(folder/"input.json")["w0_id"]
    ref = {}
    for k in ("main","half"):
        key = "rk4" if k=="main" else "rk4half"
        ref[key] = load_archive(f"check-{frame:02d}-{k}")[2]["spectra"]
    for key,steps in (("ab2",2000),("ab2half",4000)):
        out = ref[key] = np.full((6,2,92),np.nan)
        for r in rows(REFINE/"shells.csv"):
            if int(r["frame"])==frame and int(r["steps"])==steps:
                t = round(float(r["t"])*20)
                out[t,:,int(r["shell"])] = [float(r[k]) for k in KEYS]
        require(np.isfinite(out).all(),"truncated AB2")
    require(np.array_equal(ref["ab2"],trajectory(folder/"dns.json",files,initial_id)),
            "AB2 reference audit mismatch")
    les = {}
    for regime,model in itertools.product(REGIMES,MODELS):
        tag = "main" if model=="ngm6" else regime
        les[regime,model] = trajectory(folder/f"{model}_{tag}.json",files,initial_id)
    out = {}
    for k,w in {**ref,**les}.items():
        require(np.array_equal(w[0],ref["ab2"][0]),"initial shell values disagree")
        out[k] = np.einsum("t,tci->ci",WEIGHTS,w)
    return out


def relation(x,b,c,f):
    d = np.dot(x-c,x-c)-np.dot(b-c,b-c)
    effect = 2*np.dot(x-b,f-c)
    d1 = np.dot(x-f,x-f)-np.dot(b-f,b-f)
    require(abs(d1-(d-effect))<=5e-13*max(np.dot(x-f,x-f),np.dot(b-f,b-f),abs(d)),"gap identity")
    norm = np.linalg.norm
    return dict(gap_base=(norm(x-c)-norm(b-c))/norm(c),
                gap_new=(norm(x-f)-norm(b-f))/norm(f),relative_reference=norm(f-c)/norm(c),
                bound=2*norm(x-b)*norm(f-c)/abs(d) if d else math.inf,
                squared_fraction=effect/d if d else None,flip=int(d*d1<0),tie=int(d*d1==0))


def evaluate():
    compare_audit()
    for case in CHECKS:
        require(verify(case)["warnings"]==0,"flagged short trajectory")
    original = {(int(r["frame"]),r["regime"],r["method"]):r
                for r in rows(HOLD/"tables"/"frames.csv")}
    alt = {(int(r["frame"]),r["metric"][-1],r["model"]):float(r["fine"])
           for r in rows(REFINE/"scores.csv") if r["frame"]!="mean"}
    scores,gaps = [],[]
    for frame in STARTS:
        spec = collected(frame)
        for (k,metric),(part,lo,hi),regime,ref in itertools.product(
                enumerate(KEYS),RANGES,REGIMES,REFERENCES):
            tags = dict(frame=frame,regime=regime,shells=part,metric=metric,reference=ref)
            sl = lambda key:spec[key][k,lo:hi]
            target = sl(ref)
            for model in MODELS:
                pred = sl((regime,model))
                score = np.linalg.norm(pred-target)/np.linalg.norm(target)
                scores.append(dict(**tags,model=model,score=score))
                if part=="1-64" and ref=="ab2":
                    v = float(original[frame,regime,model]["mean_"+metric])
                    close(score,v,"archived score",2e-15)
                if part=="1-64" and regime=="main" and ref=="ab2half":
                    close(score,alt[frame,metric,model],"reference step audit",2e-15)
                if ref!="ab2" and model!="band":
                    gaps.append(dict(**tags,model=model,
                                     **relation(pred,sl((regime,"band")),sl("ab2"),target)))
    summary = []
    for regime,(part,_,_),metric,ref,model in itertools.product(REGIMES,RANGES,KEYS,REFERENCES,MODELS):
        values = [r["score"] for r in scores if (r["regime"],r["shells"],r["metric"],
                  r["reference"],r["model"])==(regime,part,metric,ref,model)]
        require(len(values)==3,"missing scores")
        summary.append(dict(regime=regime,shells=part,metric=metric,reference=ref,model=model,
                            mean=fmean(values)))
    return scores,gaps,summary


def main():
    scores,gaps,summary = evaluate()
    save(DATA/"short_scores.csv",scores)
    save(DATA/"short_gaps.csv",gaps)
    save(DATA/"short_means.csv",summary)
    paths = ([HERE/"EXTRA.md",HERE/"sensitivity.py",REFINE/"scores.csv",REFINE/"shells.csv",
              HOLD/"tables"/"frames.csv",DATA/"comparisons.json"]+
             [HOLD/f"frame_{j:02d}"/"complete.json" for j in STARTS]+
             [DATA/k for k in ("short_scores.csv","short_gaps.csv","short_means.csv")])
    signed = {str(p.relative_to(SHORT.parent)):digest(p) for p in paths}
    (DATA/"short_sources.json").write_text(json.dumps(signed,sort_keys=True,indent=2)+"\n")
    for region in ("1-64","1-32","33-64"):
        items = [r for r in gaps if r["shells"]==region]
        print(region,"pairs",len(items),"flips",sum(r["flip"] for r in items),
              "band wins",sum(r["gap_new"]>0 for r in items),"bound",max(r["bound"] for r in items))
    for reg,metric in itertools.product(REGIMES,KEYS):
        for ref in REFERENCES:
            y = [r["mean"] for r in summary if r["regime"]==reg and r["metric"]==metric and
                 r["shells"]=="1-64" and r["reference"]==ref]
            print(reg,metric,ref,*(f"{z:.6g}" for z in y),"gain",1-y[-1]/min(y[:-1]))


if __name__=="__main__":
    main()
