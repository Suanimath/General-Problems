"""Compare material surrogates on geometries retuned by a common GPU pass."""
from base import measure, names, save
from finish import solve
import numpy as np
from pathlib import Path
import json


def compare():
    with np.load("models/r2schur.npz") as src:
        data={key: src[key] for key in src.files}
    with np.load("models/r2ch_coarse.npz") as src:
        checked={key:src[key]for key in src.files}
    assert np.array_equal(data["i"],checked["i"])
    assert np.array_equal(data["s"],checked["s"])
    assert np.array_equal(data["source"],checked["source"])
    reports=[]
    for label in np.unique(data["source"]):
        group=np.flatnonzero(data["source"]==label)
        # The same number of front-to-back rays is used for every proxy test.
        actual=[];viol=[]
        for j in group:
            z,i,s=(checked[k][j]for k in ('z','i','s'))
            u,violation,_=measure(z,i,s,3,.00005)
            actual.append(u*u if np.isfinite(u) and u<3. else np.nan)
            viol.append(violation)
        actual=np.array(actual)
        v=data["h"][group]
        record=dict(source=label,selected=int(len(group)),measured=int(np.sum(np.isfinite(actual))))
        def errors(mask):
            def stats(estimate):
                y=abs(estimate[mask]-actual[mask])
                return dict(median_rms_squared_error=float(np.median(y)),
                    mean_rms_squared_error=float(np.mean(y)))
            return dict(count=int(mask.sum()),with_curvature=stats(v[:,1]),GN=stats(v[:,2]))
        record["finite_below_3"]=errors(np.isfinite(actual))
        record["native_violation_below_1e-6"]=int(np.sum((np.array(viol)<1.e-6)&np.isfinite(actual)))
        close=np.isfinite(actual)&(v[:,3]<=1.)
        if close.sum():record["close"]=errors(close)
        j=np.nanargmin(actual)
        record["lowest"]=dict(glasses=[names[d]for d in checked["i"][group[j]]],
                           RMS_um=float(np.sqrt(actual[j])),predictor_rank=int(j)+1)
        reports.append(record)
        print(record)
    Path('runs/r2_predictor.json').write_text(json.dumps(reports,indent=2)+"\n")


def alternate():
    with np.load("models/r2ch.npz") as src:
        Z,I,S,C=[src[k]for k in ("z","i","s","c")]
    ix=np.flatnonzero(S==11);a=ix[C[ix].argmin()]
    eps=.00001
    z=solve(Z[a],I[a],11,eps=eps)
    u,violation,state=measure(z,I[a],11,5,eps)
    print("back candidate",u,violation,state)
    assert violation<1.e-8
    save('r2back',z,I[a],11,k=5,eps=eps)


if __name__=="__main__":
    compare()
    alternate()
