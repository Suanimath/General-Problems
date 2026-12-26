"""Supplementary, post-unblinding diagnostics defined in EXTRA.md."""
import argparse
from pathlib import Path
import time
import numpy as np
from fields import (SIZES,case_samples,ft,inv,resize,grid,ngm,reference,geometry,
                    velocity_vorticity,product,outer,transfers,resolved)
from model import candidate,patch,compact
from summarize import save


def cross(a,b,weight=1):
    result=(a.conj()*b).real*weight
    result[:,1:-1]*=2
    return result.sum()


def norm(a,weight=1):
    return np.sqrt(cross(a,a,weight))


def recovery(case,index,w,fine,z):
    """Evaluate predicted hidden modes against their direct fine coefficients."""
    n=w.shape[0]
    m=z.shape[0]
    K=n//2
    x,y,_,iq,_,_=grid(m)
    r=np.maximum(x,np.abs(y))/K
    target=resize(fine,m)*((r>=1)&(r<17/16))
    row={"case":case,"index":index}
    low=w/grid(n)[-1]
    for k,metric in (("e",True),("z",False)):
        u=iq if metric else 1.
        b=norm(target,u)
        a=norm(z,u)
        total=norm(fine,grid(fine.shape[0])[3] if metric else 1.)**2
        visible=norm(low,grid(n)[3] if metric else 1.)**2
        row[k+"_fraction"]=b*b/(total-visible)
        row[k+"_cosine"]=cross(target,z,u)/(b*a)
        row[k+"_amp"]=a/b
        row[k+"_skill"]=1-norm(target-z,u)**2/b**2
    return row


def right_sides(t):
    """Low Fourier coefficients from velocity stress and vorticity flux."""
    x,y,*_=grid(t.shape[-2])
    return -1j*(x*t[3]+y*t[4]),(x*x-y*y)*t[1]+x*y*(t[2]-t[0])


def one(case,index,omega,out):
    n=SIZES[case]
    w,t=reference(omega,n)
    f=velocity_vorticity(w)
    vv=outer(inv(f))
    base=product(f,n,3*n//2)
    true=resize(ft(t+vv),n)
    obs,obs2=right_sides(true)
    nogs,_=right_sides(base)
    ll=resolved(w)
    coord=resize(ft(ll+vv),n)
    low,_=right_sides(coord)
    a,z,total,_=candidate(w,details=True)
    ring=recovery(case,index,w,ft(omega),z)
    methods={"FDNS":true,"LL":coord,"no_SGS":base,"band":total}
    fields={"FDNS":t,"LL":ll,"band":a,"NGM6":ngm(w,3),
            "patch":patch(w,pad=35/32),"compact":compact(w)}
    for name in ("NGM6","patch","compact"):
        methods[name]=resize(ft(fields[name]+vv),n)
    methods["NGM6_proj"]=base+resize(ft(ngm(w,3,project=True)),n)
    rows=[]
    for name,data in methods.items():
        r,s=right_sides(data)
        rows.append(dict(case=case,index=index,model=name,
                         flux_vs_ll=norm(r-obs)/norm(obs-low),
                         flux_vs_none=norm(r-obs)/norm(obs-nogs),
                         curl_vs_ll=norm(s-obs2)/norm(obs2-right_sides(coord)[1]),
                         consistency=norm(r-s)/norm(r),
                         rms_full=norm(obs),rms_model=norm(r),
                         rms_err=norm(r-obs),rms_ll_err=norm(obs-low)))
    if index==0:
        geom=geometry(w)
        start=(n-128)//2
        power={name:transfers(b,geom)[0][start:start+128,start:start+128]
               for name,b in fields.items()}
        limit=np.quantile(abs(power["FDNS"]),.99)
        # Integer storage is for display only. Metrics above always use doubles.
        maps={name:np.rint(127*np.clip(v/limit,-1,1)).astype(np.int8) for name,v in power.items()}
        np.savez_compressed(out/f"case{case}-preview.npz",limit=limit,**maps)
    return ring,rows


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("src",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("cases",type=int,nargs="+",choices=list(SIZES))
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    for case in a.cases:
        start=time.process_time()
        hidden=[];force=[]
        for i,o in case_samples(a.src,case,"test",range(20)):
            h,r=one(case,i,o,a.out)
            hidden.append(h); force.extend(r)
            if i%5==4:
                print(case,i+1,round(time.process_time()-start,2),flush=True)
        save(a.out/f"case{case}-hidden.csv",hidden)
        save(a.out/f"case{case}-rhs.csv",force)
