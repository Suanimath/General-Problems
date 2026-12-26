"""Cross-check the symmetry repair on the original 4x20 public frames."""
import argparse
from pathlib import Path
import numpy as np
from phase_grid import predict, phase, ft, inv, resize, grid, velocity_vorticity,outer
from model import rates
from fields import SIZES,case_samples,reference,geometry,score,product
from diagnostics import recovery,right_sides,norm
from assess import raw_digest
from summarize import save,collect,read,col

NAMES=("band","aligned","twice")
SHIFTS=((1,0),(0,8),(16,16),(1/3,-2/5))


def compare_shifts(w,name,base,z,r):
    n=len(w)
    for dx,dy in SHIFTS:
        p=phase(n,(dx,dy))
        _,target,q,_=predict(w*p,name)
        ring=norm(target-z*phase(len(z),(dx,dy),n))/norm(z)
        total=norm(q-r*p)/norm(r)
        # The coarse Galerkin advection is translation equivariant.
        sgs=norm(q-r*p)/norm(r-base)
        whole=int(float(dx).is_integer() and float(dy).is_integer())
        if (name=="aligned" or (name=="twice" and whole)) and max(ring,total,sgs)>1.e-9:
            raise ArithmeticError((dx,dy,name,ring,total,sgs))
        yield dict(model=name,dx=dx,dy=dy,whole=whole,ring=ring,total=total,sgs=sgs)


def one(c,j,o,main):
    n=SIZES[c]
    w,t=reference(o,n)
    geom=geometry(w)
    f=velocity_vorticity(w)
    _,_,_,_,_,g=grid(n)
    r_fdns=right_sides(resize(ft(t+outer(inv(f))),n))[0]
    r0=right_sides(product(f,n,3*n//2))[0]
    ll=g*right_sides(product(velocity_vorticity(w/g),n,3*n//2))[0]
    scores=[]
    shifts=[]
    fine=ft(o)
    for name in NAMES:
        tau,z,r,aux=predict(w,name)
        rec=score(tau,t,geom)
        if name=="band":
            old=main["point","band"][c][j]
            for key in ("pt_cc","pt_rel","pz_cc","pz_rel","pt_mean","t12_cc"):
                if abs(rec[key]-float(old[key]))>1.e-9:
                    raise ValueError((c,j,name,key))
        en,ze=rates(w/g,r/g)
        if max(ze,n*n*en-ze)>1.e-8:
            raise ArithmeticError("budget violation")
        vals=dict(**recovery(c,j,w,fine,z),model=name,**rec,**aux,
                  energy_dot=en,enstrophy_dot=ze,versus_ll=norm(r-r_fdns)/norm(ll-r_fdns))
        scores.append(vals)
        if j==0:
            shifts.extend(dict(case=c,**s) for s in compare_shifts(w,name,r0,z,r))
    return scores,shifts


def evaluate(dns,main_path,out):
    cases,_,data,h=collect(main_path,"test")
    out.mkdir(parents=True,exist_ok=True)
    for c in cases:
        records=[]
        checks=[]
        for i,w in case_samples(dns,c,"test",range(20)):
            if raw_digest(w)!=h[c,i]:
                raise ValueError("input mismatch")
            rows,tests=one(c,i,w,data)
            records.extend(rows)
            checks.extend(tests)
            if i%5==4:
                print(c,i+1,flush=True)
        save(out/f"case{c}.csv",records)
        save(out/f"case{c}_shifts.csv",checks)


def summarize(out):
    cases=[]
    for c in SIZES:
        raw=read(out/f"case{c}.csv")
        for name in NAMES:
            x=[a for a in raw if a["model"]==name]
            current=[a for a in raw if a["model"]=="band"]
            if [int(r["index"]) for r in x]!=list(range(20)):
                raise ValueError("frame count")
            delta=col(x,"pt_cc")-col(current,"pt_cc")
            rec=dict(case=c,model=name,frames=20,delta_cc=delta.mean(),
                     wins_band=int(np.sum(delta>0)),min_taper=min(col(x,"taper")))
            for k in ("pt_cc","pt_rel","pz_cc","pz_rel","t12_cc","t12_rel",
                      "e_skill","z_skill","versus_ll"):
                rec[k]=col(x,k).mean()
            for tag in ("pt","pz"):
                rec[tag+"_ratio"]=sum(col(x,tag+"_mean"))/sum(col(x,tag+"_true"))
            cases.append(rec)
    for name in NAMES:
        sub=[x for x in cases if x["model"]==name]
        row=dict(case="macro",model=name)
        for k in list(sub[0])[2:]:
            agg=min if k=="min_taper" else sum if k in ("frames","wins_band") else np.mean
            row[k]=agg([a[k] for a in sub])
        cases.append(row)
    save(out/"single.csv",cases)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--dns",type=Path)
    p.add_argument("--raw",type=Path,default=Path("../public_dns/data/test"))
    opts=p.parse_args()
    if opts.dns:
        evaluate(opts.dns,opts.raw,opts.out)
    summarize(opts.out)
