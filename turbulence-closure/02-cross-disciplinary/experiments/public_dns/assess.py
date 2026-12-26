"""A priori scoring on the public splits. Run in this directory."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import time
import numpy as np
from fields import (SIZES,case_samples,reference,geometry,transfers,cc,score,
                    ngm,resolved,grid,outer,inv,velocity_vorticity,product)
from model import candidate,band,compact,tail,rates,patch
from controls import regularizers,highpass_estimates

# Blind test uses every available test frame. Development excludes K1 dupe (4).
DEV=(0,1,8,20,36,52,68,84)
NGM_ORDERS=(1,2,3,4,5,6)
TIGHT=35/32


def adm(wh,order,project,consistent=True):
    """Van Cittert filtered-product baselines. Order is last series index."""
    n=wh.shape[0]
    g=grid(n)[-1]
    wstar=wh*((1-(1-g)**(order+1))/g)
    estimate=velocity_vorticity(wstar)
    low=velocity_vorticity(wstar*g if consistent else wh)
    total=g*product(estimate,n,3*n//2)
    if project:
        return inv(total-product(low,n,3*n//2))
    return inv(total)-outer(inv(low))


def projected_truth(w,truth):
    low=velocity_vorticity(w)
    n=w.shape[0]
    return truth+outer(inv(low))-inv(product(low,n,3*n//2))


def predictions(w,project,full=True):
    """This function has no access to high frequencies or target arrays."""
    n=w.shape[0]
    yield "LL",resolved(w,project=project),{}
    orders=NGM_ORDERS if full else (2,3)
    for r,x in enumerate(ngm(w,max(orders),return_series=True,project=project),1):
        if r in orders:
            yield "NGM"+str(2*r),x,{}
    if full:
        for order in (4,19):
            yield f"ADM{order}",adm(w,order,project),{}
        yield "ADM4raw",adm(w,4,project,False),{}
    yield "compact",compact(w,project=project),{}
    if not project:
        yield "tight",compact(w,pad=TIGHT),{}
        yield "pad9",compact(w,coefficient=0),{}
        yield "pad35",compact(w,coefficient=0,pad=TIGHT),{}
        yield "pad10",compact(w,coefficient=0,pad=1.25),{}
        yield "compact10",compact(w,pad=1.25),{}
        yield "exact_quad",compact(w,pad=1.5),{}
    if full and not project:
        yield "patch",patch(w,pad=TIGHT),{}
        yield "patch9",patch(w),{}
        yield "patch10",patch(w,pad=1.25),{}
        for name,t in highpass_estimates(w):
            yield name,t,{}
        for name,t in regularizers(w):
            yield name,t,{}
        yield "score_only",candidate(w,scale=0,guard=False),{}
        yield "no_tail",candidate(w,scale=0),{}
        yield "no_score",candidate(w,gain=0),{}
        yield "no_guard",candidate(w,guard=False),{}
        yield "fixed_cov",band(w,gain=1.5,covariance=.35),{}
        yield "unit_gain",candidate(w,gain=1.),{}
    tau,z,total,nu=candidate(w,project=project,details=True)
    kx,ky,q,_,_,g=grid(n)
    raw=w/g
    rhs=-(1j*kx*total[3]+1j*ky*total[4])/g
    er=((kx*kx-ky*ky)*total[1]+kx*ky*(total[2]-total[0]))/g
    e,zz=rates(raw,rhs)
    check=np.linalg.norm(er-rhs)/max(np.linalg.norm(rhs),1.e-300)
    if max(zz,n*n*e-zz)>1.e-8 or check>1.e-7:
        raise ArithmeticError(("inconsistent product",zz,n*n*e-zz,check))
    yield "band",tau,dict(mu=tail(w),nu=nu,e=e,z=zz,curl_error=check,
                          hidden_energy=float(np.mean(inv(z)**2)))


def frame_scores(w,truth,project=False,full=True):
    y=projected_truth(w,truth) if project else truth
    geom=geometry(w)
    ground=transfers(y,geom)[0]
    base=None
    for name,t,extra in predictions(w,project,full):
        if not np.isfinite(t).all():
            raise ArithmeticError("nonfinite "+name)
        v=score(t,y,geom)
        p=transfers(t,geom)[0]
        if name=="LL":
            base=p.copy()
        if name=="NGM2" and not project:
            if np.max(np.abs(p))>1.e-11*max(1.,np.max(np.abs(ground))):
                raise ArithmeticError("nonzero NGM2 power")
            p=np.zeros_like(ground)
            v.update(pt_cc=np.nan,pt_rel=1.,pt_mean=0.)
        v["res_cc"]=cc(p-base,ground-base)
        v["res_rel"]=np.linalg.norm(p-ground)/np.linalg.norm(base-ground)
        v["pt_sign_match"]=np.mean(np.sign(p)==np.sign(ground))
        v["pt_abs"]=np.mean(np.abs(p-ground))
        v["pt_std"]=np.std(p)
        v["ref_std"]=np.std(ground)
        yield dict(mode="project" if project else "point",model=name,**v,**extra)


def raw_digest(omega):
    return sha256(np.ascontiguousarray(omega,dtype="<f8").tobytes()).hexdigest()


def run_case(src,dest,case,split,full=True):
    dest.mkdir(parents=True,exist_ok=True)
    out=dest/f"case{case}-{split}.csv"
    if out.exists():
        raise FileExistsError(f"Choose a clean output directory. Found {out}")
    ids=range(20) if split=="test" else DEV
    wall=time.perf_counter()
    cpu=time.process_time()
    with out.with_suffix(".part").open("w",newline="") as f:
        writer=None
        for i,omega in case_samples(src,case,split,ids):
            digest=raw_digest(omega)
            w,truth=reference(omega,SIZES[case])
            del omega
            for pr in (False,True):
                for stats in frame_scores(w,truth,pr,full):
                    row=dict(case=case,split=split,index=i,raw_sha256=digest,**stats)
                    if writer is None:
                        header=list(row)+["mu","nu","e","z","curl_error","hidden_energy"]
                        writer=csv.DictWriter(f,fieldnames=header,lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
            f.flush()
            print(split,case,i,round(time.process_time()-cpu,3),
                  round(time.perf_counter()-wall,3),flush=True)
    out.with_suffix(".part").rename(out)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("src",type=Path)
    parser.add_argument("dest",type=Path)
    parser.add_argument("split",choices=["train","test"])
    parser.add_argument("cases",type=int,choices=list(SIZES),nargs="+")
    parser.add_argument("--short-development",action="store_true")
    args=parser.parse_args()
    if args.split=="test" and args.short_development:
        parser.error("cannot remove controls on test")
    for c in args.cases:
        run_case(args.src,args.dest,c,args.split,not args.short_development)
