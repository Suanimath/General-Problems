"""Confirm that speed.cpp measures the same quantities on all 80 test frames.

Compares every returned array with the double-precision Python specification,
and compares the resulting scores with the archived per-frame metrics. This
does not choose any coefficients or timing plans.
"""
import argparse
from pathlib import Path
import numpy as np
from timing import make,python_reference,MODES
from fields import case_samples,SIZES,reference,geometry,score
from summarize import collect,save
from assess import projected_truth,raw_digest


def check_case(lib,dns,data,hashes,case):
    plans={}
    try:
        for mode,models in MODES.items():
            for model in models:
                plans[mode,model]=make(lib,SIZES[case],model,mode=="project")
        for j,frame in case_samples(dns,case,"test",range(20)):
            if raw_digest(frame)!=hashes[case,j]:
                raise ValueError("incorrect input file")
            w,t=reference(frame,SIZES[case])
            w=np.ascontiguousarray(w)
            ref={"point":t,"project":projected_truth(w,t)}
            geom=geometry(w)
            for (mode,m),plan in plans.items():
                target=python_reference(w,m,mode=="project")
                before=w.copy()
                value=plan(w)
                if not np.array_equal(w,before):
                    raise ArithmeticError("plan modified its input")
                err=(target-value).reshape(5,-1)
                field_rel=np.linalg.norm(err,axis=1)/np.linalg.norm(target.reshape(5,-1),axis=1)
                measured=score(value,ref[mode],geom)
                metrics=data[mode,m][case][j]
                keys=("pt_cc","pt_rel","pt_mean","pz_cc","pz_rel","pz_mean","t12_cc","t12_rel")
                diff=np.array([abs(measured[k]-float(metrics[k])) for k in keys])
                if not (np.all(field_rel<2.e-10) and np.all(diff<1.e-8)):
                    raise ArithmeticError((case,j,mode,m,field_rel,diff))
                yield dict(case=case,index=j,mode=mode,model=m,max_abs=np.abs(err).max(),
                           max_rel=field_rel.max(),max_metric=diff.max(),pt_cc=measured["pt_cc"],
                           cc_diff=diff[0])
            if not (j+1)%5:
                print(case,j+1,flush=True)
    finally:
        for plan in plans.values():
            plan.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("lib",type=Path)
    p.add_argument("dns",type=Path)
    p.add_argument("raw",type=Path)
    p.add_argument("dest",type=Path)
    opts=p.parse_args()
    cases,_,data,hashes=collect(opts.raw,"test")
    records=[]
    for c in cases:
        records.extend(check_case(opts.lib.resolve(),opts.dns,data,hashes,c))
    save(opts.dest,records)
    print("Validated",len(records)*5,"fields.",max(d["max_rel"] for d in records),
          max(d["max_metric"] for d in records))


if __name__=="__main__":
    main()
