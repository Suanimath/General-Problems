"""Sign and product-convention diagnostics, after opening the test set."""
import argparse
from pathlib import Path
import numpy as np
from fields import (SIZES,case_samples,ft,resize,grid,inv,outer,
                    velocity_vorticity,reference,ngm,geometry,transfers,cc,score)
from model import candidate,rates
from assess import projected_truth
from diagnostics import cross,right_sides
from summarize import save


def directions(omega,case,j):
    n=SIZES[case]
    kf=4 if case<=2 else 25
    wh,t=reference(omega,n)
    n0=omega.shape[0]
    fine=ft(omega)
    kx,ky,q,iq,_,_=grid(n0)
    g=grid(n)[-1]
    w=wh/g
    geom=geometry(wh)
    base=outer(inv(velocity_vorticity(wh)))
    rhs,_=right_sides(resize(ft(t+base),n))
    e,z=rates(w,rhs/g)
    high=np.maximum(kx,abs(ky))>=n//2
    visc=1/(100000 if case==4 else 20000)
    energy=cross(fine,fine,high*iq)
    enstrophy=cross(fine,fine,high)
    palin=cross(fine,fine,q*high)
    total=cross(fine,fine,iq)
    # Fully reversed sign, retaining identical physical Fourier projections.
    a,_,_,nu=candidate(-wh,details=True)
    reversed_stats=score(a,t,geometry(-wh))
    mvr=-np.mean(transfers(t,geom)[0])
    zvr=-np.mean(transfers(t,geom)[1])
    row=dict(case=case,index=j,energy_out=-e,enstrophy_out=-z,
             high_u2=energy,high_w2=enstrophy,high_grad_w2=palin,
             e_loss_nu=visc*enstrophy,z_loss_nu=visc*palin,
             e_loss=visc*enstrophy+.1*energy,z_loss=visc*palin+.1*enstrophy,
             x_only=cross(fine,fine,(ky==0)*iq)/total,
             y_only=cross(fine,fine,(kx==0)*iq)/total,
             force_x=fine[0,kf].real,force_y=fine[kf,0].real,
             reverse_nu=nu,reverse_ref_P=mvr,reverse_ref_Z=zvr,
             reverse_P=reversed_stats["pt_mean"],reverse_Z=reversed_stats["pz_mean"],
             reverse_cc=reversed_stats["pt_cc"],reverse_rel=reversed_stats["pt_rel"])
    # NGM sign cancels. Change only one product convention at a time.
    point=transfers(t,geom)[0]
    proj=transfers(projected_truth(wh,t),geom)[0]
    for project in (False,True):
        series=ngm(wh,3,project=project,return_series=True)
        for idx in (1,2):
            p=transfers(series[idx],geom)[0]
            prefix=f"ngm{2*idx+2}_"+("project" if project else "point")
            row[prefix+"_vs_point"]=cc(p,point)
            row[prefix+"_vs_project"]=cc(p,proj)
    return row


def summarize(rows):
    avg=lambda k:np.mean([a[k] for a in rows])
    pick=("energy_out","enstrophy_out","e_loss_nu","e_loss","z_loss_nu","z_loss",
          "x_only","y_only","force_x","force_y","reverse_cc","reverse_rel")
    columns=tuple(pick)+tuple(k for k in rows[0] if k.startswith("ngm"))
    return {**{k:avg(k) for k in columns},
            "e_loss_ratio":avg("energy_out")/avg("e_loss"),
            "z_loss_ratio":avg("enstrophy_out")/avg("z_loss"),
            "reverse_ratio_P":avg("reverse_P")/avg("reverse_ref_P"),
            "reverse_ratio_Z":avg("reverse_Z")/avg("reverse_ref_Z")}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("src",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    records=[]
    for c in SIZES:
        rows=[]
        for j,w in case_samples(a.src,c,"test",range(20)):
            rows.append(directions(w,c,j))
            if j%5==4:
                print(c,j+1,flush=True)
        save(a.out/f"case{c}-orientation.csv",rows)
        summary=summarize(rows)
        records.append(dict(case=c,**summary))
    overall={k:np.mean([r[k] for r in records]) for k in records[0] if k!="case"}
    save(a.out/"orientation.csv",records+[dict(case="macro",**overall)])
