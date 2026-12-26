"""Audit records and compare long-run means with the 20 original start fields."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
from simulate import METHODS,FRAMES,STEPS,GAP,DT,ROLLOUT,EXPECTED,sha
from run import save_rows

FIELDS=("energy","enstrophy","e_hi","z_hi","flatness","tail3","max_abs","cfl")
SPAN=STEPS//GAP//2+1


def read(path):
    return json.loads(path.read_text())


def spectra_check(samples,fields):
    if (samples.ndim!=3 or samples.shape[:2]!=(len(fields),2) or
            samples.shape[2]<65 or not np.isfinite(samples).all() or (samples<0).any()):
        raise ValueError("spectrum shape or sign")
    for i,desc in enumerate(fields):
        for s,key,hi in ((0,"energy","e_hi"),(1,"enstrophy","z_hi")):
            a=samples[i,s]
            if (not np.isclose(a.sum(),desc[key],rtol=1.e-13,atol=1.e-14) or
                    not np.isclose(a[33:].sum()/a.sum(),desc[hi],rtol=1.e-13,atol=1.e-14)):
                raise ArithmeticError("inconsistent energy or tail")


def moments(fields):
    return np.array([[item[k] for k in FIELDS] for item in fields])


def trapezoid(x):
    if len(x)!=SPAN:
        raise ValueError("wrong averaging interval")
    weights=np.ones(SPAN)
    weights[[0,-1]]=.5
    return np.average(x,axis=0,weights=weights)


def error(x,y):
    scores=np.linalg.norm(x[:,1:65]-y[:,1:65],axis=1)/np.linalg.norm(y[:,1:65],axis=1)
    return dict(distance_E=scores[0],distance_Z=scores[1])


def input_records(root,reference):
    inventory=read(root/"initial.json")
    fields=inventory["filtered"]
    if inventory["sources"]!=EXPECTED or [r["frame"] for r in fields]!=list(range(20)):
        raise ValueError("wrong source")
    spectra=np.load(root/"initial.npz",allow_pickle=False)["spectra"]
    spectra_check(spectra,fields)
    for j,f in enumerate(fields):
        meta=read(reference/f"frame_{j:02d}"/"input.json")
        if f["field_id"]!=meta["w0_id"]:
            raise ValueError("initial condition mismatch")
    return fields,spectra


def select_record(root,cuda,j,method,fields):
    """At migration boundaries each (initial condition, closure) has a single owner."""
    cpu=root/f"{j:02d}-{method}"
    gpu=cuda/f"long{j:02d}"/f"frame_{j:02d}"/cpu.name
    if cpu.with_suffix(".json").exists():
        if gpu.with_suffix(".json").exists():
            raise ValueError("duplicate long trajectory")
        return cpu
    meta=read(gpu.parent.parent/"run.json")
    if (meta["input_sha256"]!=EXPECTED or meta["mode"]!="long" or j not in meta["frames"]
            or meta["precision"]!="float64/complex128"
            or read(gpu.parent/"input.json")["w0_id"]!=fields[j]["field_id"]):
        raise ValueError("wrong CUDA input or mode")
    manifest=read(gpu.parent/"complete.json")["files"]
    for f in (gpu.parent/"input.json",gpu.with_suffix(".json"),gpu.with_suffix(".npz")):
        if sha(f)!=manifest[f.name]:
            raise ValueError("corrupt CUDA archive")
    return gpu


def trajectory(path,j,method,fields,reference):
    info=read(path.with_suffix(".json"))
    if info.get("backend","").startswith("cuda"):
        info.update(max_good_peak=info["max_sampled_peak"],cpu_s=None,
                    job_s=info["total_wall_s"],mu_capped=info.get("capped"),
                    guard_excess=info.get("excess"))
        if info["executed"]<info["attempted"] or info["gpu_s"]<=0.:
            raise ValueError("incorrect CUDA step count or timing")
    if (info["frame"]!=j or info["method"]!=method or info["dt"]!=DT
            or info["steps"]!=STEPS or info["gap"]!=GAP or
            sha(path.with_suffix(".npz"))!=info["spectra_sha256"]):
        raise ValueError("trajectory identity or version")
    t=info["trace"]
    spectra=np.load(path.with_suffix(".npz"),allow_pickle=False)["spectra"]
    scalars=[r["filtered"] for r in t]
    spectra_check(spectra,scalars)
    if t[0]["field_id"]!=fields[j]["field_id"]:
        raise ValueError("start digest mismatch")
    for k,r in enumerate(t):
        if k*GAP!=r["step"] or abs(k*GAP*DT-r["t"])>1.e-12:
            raise ArithmeticError("time mismatch")
    state=moments(scalars)
    ok=info["status"]=="complete"
    if ok and (len(t)!=STEPS//GAP+1 or info["attempted"]!=STEPS or
               np.any(state[:,:2]>100*state[0,:2]) or info["max_good_peak"]>1.e4):
        raise ValueError("failure monitor disagrees with file status")
    old=read(reference/f"frame_{j:02d}"/f"{method}_main.json")
    match=diff=None
    if len(t)>1 and old["status"]=="complete":
        x=old["trace"][-1]
        match=t[1]["field_id"]==x["field_id"]
        diff=max(abs(x["filtered"][k]-scalars[1][k]) for k in FIELDS)
        if diff>1.e-9:
            raise ArithmeticError("500-step state mismatch")
    report=dict(frame=j,method=method,status=info["status"],attempted=info["attempted"],
                final_logged_t=t[-1]["t"],peak=info["max_good_peak"],
                backend=info.get("backend","cpu-fftw"),cpu_s=info["cpu_s"],
                gpu_s=info.get("gpu_s"),wall_s=info["wall_s"],job_s=info["job_s"],
                hash_match_at_500=match,max_diff_at_500=diff)
    for a in ("E","Z"):
        b=[x["budget"] for x in t[1:]]
        report["max_defect_"+a]=max((abs(q[a+"_defect"]) for q in b),default=None)
        report["max_balance_"+a]=max((abs(q[a+"_dt"]-q[a+"_nl_step"]-q[a+"_injection"]
                             +q[a+"_drag"]+q[a+"_visc"]) for q in b),default=None)
    for k in ("checked","triggers","mu_capped","guard_excess"):
        report[k]=info.get(k)
    for i,k in enumerate(FIELDS):
        report["peak_"+k]=state[:,i].max()
    return report,state,spectra


def describe(method,frame,x,sp,target):
    return dict(method=method,frame=frame,**dict(zip(FIELDS,x,strict=True)),**error(sp,target))


def table(root,reference,cuda):
    fields,spectra=input_records(root,reference)
    target=spectra.mean(axis=0)
    init=moments(fields)
    means=[describe("initial20","all",init.mean(axis=0),target,target)]
    for j in FRAMES:
        means.append(describe("initial",j,init[j],spectra[j],target))
    means.append(describe("initial3","all",init[list(FRAMES)].mean(axis=0),
                          spectra[list(FRAMES)].mean(axis=0),target))
    attempts=[]
    history=[]
    shell_rows=[]
    failures=[]
    ensembles={"initial20":target,"initial3":spectra[list(FRAMES)].mean(axis=0)}
    for method in METHODS:
        filtered=[]
        models=[]
        for j in FRAMES:
            path=select_record(root,cuda,j,method,fields)
            meta,raw,sp=trajectory(path,j,method,fields,reference)
            attempts.append(meta)
            for i,x in enumerate(raw):
                history.append(dict(method=method,frame=j,t=i*DT*GAP,**dict(zip(FIELDS,x,strict=True))))
            if meta["status"]!="complete":
                continue
            stats=trapezoid(raw[-SPAN:])
            shells=trapezoid(sp[-SPAN:])
            means.append(describe(method,j,stats,shells,target))
            filtered.append(stats)
            models.append(shells)
        failures.append(dict(method=method,attempts=len(FRAMES),completed=len(models),
                             failed=len(FRAMES)-len(models)))
        if len(models)==len(FRAMES):
            ensembles[method]=np.mean(models,axis=0)
            means.append(describe(method,"all",np.mean(filtered,axis=0),ensembles[method],target))
    for m,section in ensembles.items():
        for j,(e,z) in enumerate(section.T):
            shell_rows.append(dict(model=m,shell=j,E=e,Z=z))
    # Scale of variability in three distinct initial fields; not a p-value.
    variations=[]
    for triplet in itertools.combinations(range(20),3):
        idx=list(triplet)
        variations.append(describe("initial","-".join(map(str,idx)),init[idx].mean(axis=0),
                                   spectra[idx].mean(axis=0),target))
    spread=[]
    for key in FIELDS+("distance_E","distance_Z"):
        a=np.array([d[key] for d in variations])
        spread.append(dict(metric=key,count=len(a),min=a.min(),p05=np.quantile(a,.05),
                           median=np.median(a),p95=np.quantile(a,.95),max=a.max()))
    for tag,rows in (("attempts",attempts),("failure_counts",failures),("history",history),
                     ("means",means),("shells",shell_rows),("initial_spread",spread)):
        save_rows(root/(tag+".csv"),rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--holdout",type=Path,default=ROLLOUT/"holdout")
    p.add_argument("--cuda",type=Path,default=ROLLOUT.parent/"case1_cuda")
    args=p.parse_args()
    table(args.root,args.holdout,args.cuda)
