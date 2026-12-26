"""Invoke the reference py2d NumPy functions at a verified checkout (optional).

No code from py2d is embedded in this archive. We supply the locked fields and
wavenumbers and use their unmodified Tau, Sigma and energy transfer functions.
"""
import argparse
import hashlib
import os
from pathlib import Path
import sys
os.environ["JAX_PLATFORMS"]="cpu"
os.environ["JAX_ENABLE_X64"]="True"
import numpy as np
from fields import (SIZES,case_samples,grid,reference,velocity_vorticity,inv,
                    ngm,geometry,transfers,cc)
from summarize import read,save,collect
from assess import raw_digest

HERE=Path(__file__).resolve().parent


def use_checkout(root):
    expected=(HERE/"py2d.sha256").read_text().splitlines()
    for line in expected:
        digest,name=line.split()
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:
            raise ValueError("different upstream source "+name)
    sys.path.insert(0,str(root.resolve()))
    from py2d import apriori_analysis,gradient_model
    for module in (apriori_analysis,gradient_model):
        if Path(module.__file__).resolve().parent!=(root/"py2d").resolve():
            raise ValueError("different Python module loaded")
    return apriori_analysis,gradient_model


def compare(w,ref,modules):
    n=len(w)
    apr,grad=modules
    kx,ky=np.broadcast_arrays(*grid(n)[:2])
    u,v,omega=inv(velocity_vorticity(w))
    width=4*np.pi/n
    geom=geometry(w)
    target=transfers(ref,geom)
    for order in (4,6):
        kwargs=dict(filterType="gaussian",spectral=False,dealias=False)
        a=getattr(grad,f"TauGM{order}")(u,v,kx,ky,width,**kwargs)
        b=getattr(grad,f"SigmaGM{order}")(omega,u,v,kx,ky,width,**kwargs)
        power=apr.energyTransfer(u,v,*a,kx,ky,dealias=False)
        vort=apr.enstrophyTransfer(omega,*b,kx,ky,dealias=False)
        own=ngm(w,order//2)
        p,z=transfers(own,geom)
        def rel(x,y):
            return np.linalg.norm(np.array(x)-y)/np.linalg.norm(y)
        yield dict(model=f"NGM{order}",stress=rel(a,own[:3]),sigma=rel(b,own[3:]),
                   p_field=rel(power,p),z_field=rel(vort,z),pt_cc=cc(power,target[0]),
                   pz_cc=cc(vort,target[1]),pt_rel=rel(power,target[0]),pz_rel=rel(vort,target[1]),
                   pt_mean=power.mean(),pz_mean=vort.mean())


def run(repo,dns,raw,out):
    cases,_,data,ids=collect(raw,"test")
    lib=use_checkout(repo)
    rows=[]
    for c in cases:
        for j,v in case_samples(dns,c,"test",range(20)):
            if ids[c,j]!=raw_digest(v):
                raise ValueError("input mismatch")
            w,t=reference(v,SIZES[c])
            for result in compare(w,t,lib):
                prev=data["point",result["model"]][c][j]
                differences={k+"_diff":abs(result[k]-float(prev[k]))
                             for k in ("pt_cc","pz_cc","pt_rel","pz_rel","pt_mean","pz_mean")}
                rows.append(dict(case=c,index=j,**result,**differences))
            if j%5==4:
                print(c,j+1,flush=True)
        save(out,rows)
    for m in ("NGM4","NGM6"):
        sel=[r for r in rows if r["model"]==m]
        print(m,len(sel),np.mean([r["pt_cc"] for r in sel]))
        for k in ("stress","sigma","p_field","z_field","pt_cc_diff","pz_cc_diff"):
            val=np.array([r[k] for r in sel])
            if not np.isfinite(val).all():
                raise ArithmeticError((k,"nonfinite result"))
            print(k,val.max())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("py2d",type=Path)
    p.add_argument("dns",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--raw",default=HERE/"data/test",type=Path)
    a=p.parse_args()
    run(a.py2d,a.dns,a.raw,a.out)
