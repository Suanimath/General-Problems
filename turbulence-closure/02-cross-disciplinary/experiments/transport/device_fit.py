"""Replay the one-time calibration on a GPU. No time advancement of training samples.

Three closures share a fine-grid Jacobian. Charge the whole group to each
candidate as an upper bound for the offline cost on this machine.
"""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter
import json
import h5py
import numpy as np
from propagate import Four,cp,Batch
from law import DT,NU,AXIS,Model,split,grid,HERE
from angular import KINDS,fit,radial
from profile_fit import coefficients
from training import SHA
from transfer import confirm,square
from run_kf import digest,save
from development import validation
from device_io import device_info,publish


def read_only(root,src):
    if src=="case1":
        p=root/"dns"/"Case1-train.mat"
        if digest(p)!=SHA:
            raise IOError("unexpected Case 1 training file")
        with h5py.File(p) as f:
            if f["Omega"].shape!=(1024,1024,100):
                raise ValueError("unexpected training layout")
            data=np.ascontiguousarray(f["Omega"][:].transpose(2,1,0),dtype=float)
    elif src=="kf":
        p=root/"kf"/"dev-first"
        confirm(p)
        data=np.stack([np.ascontiguousarray(validation(p,t).T,dtype=float) for t in range(10,500)])
    else:
        raise ValueError(src)
    if not np.isfinite(data).all():
        raise ValueError("invalid training set")
    return data


def crop(x,n,xp=cp):
    k=min(n,x.shape[-2])//2
    y=xp.zeros((*x.shape[:-2],n,n//2+1),x.dtype)
    y[...,:k,:k]=x[...,:k,:k]
    y[...,1-k:,:k]=x[...,1-k:,:k]
    y[...,0,0]=0.
    return y


def triple(raw,n,xp=cp):
    """Common fine signal (forward normalized), with two-dimensional 3/2 de-aliasing."""
    N=raw.shape[-1]
    m=3*N//2
    w=crop(xp.fft.rfft2(raw,norm="forward"),N,xp)
    v=crop(w,m,xp)
    x=xp.arange(m//2+1,dtype=float)[None,:]
    y=xp.rint(xp.fft.fftfreq(m)*m)[:,None]
    iq=1./xp.maximum(1.,x*x+y*y)
    fields=xp.empty((4,*v.shape),dtype=v.dtype)
    for i,p in enumerate((x*iq,y*iq,x,y)):
        fields[i]=1j*p*v
    a,b,c,d=xp.fft.irfft2(fields,norm="forward")
    rhs=xp.fft.rfft2(a*d-b*c,norm="forward")
    return crop(w,n,xp),crop(rhs,n,xp)


def contraction(w,true,j,xp=cp):
    missing=true-j
    dot=lambda a,b:(a.real*b.real+a.imag*b.imag).sum(axis=0)
    # Only six sufficient statistics enter the fit. Compute the loss too.
    return xp.stack([dot(w,w),-dot(w,missing),dot(missing,missing),dot(j,j),
                                   dot(missing,j),dot(w,j)])


def group(n,count,x):
    k=n//2
    a,b,valid,mult,iq=square(n)
    label=(a*k+b)[valid]
    out=np.zeros((9,k,k))
    for i,v in zip((0,2,4,5,6,7),x,strict=True):
        out[i]=np.bincount(label,weights=(v*mult)[valid]/count,minlength=k*k).reshape(k,k)
    out[3]=out[2]*radial(k)[0]
    return out


def bracket(e,w):
    # Four.bracket evaluates the unmodified coarse bracket without reading
    # any training tables. It accepts a vanilla Batch with these two flags.
    e.w[...] = w
    Four.bracket(e,e.w,True)
    v=cp.take(e.out,e.offset,axis=1).reshape(e.w.shape)/e.r
    if e.ring:
        v*=e.phase
    v[:,0,0]=0.
    v[:,e.n//2]=0.
    v[:,:,-1]=0.
    return v


def gates(src,n,b):
    engines={}
    for key in KINDS:
        method=dict(joint="visible",line="line",ring="fast")[key]
        e=Batch(n,method,b,160,interval=DT[src],nu=NU[src],axis=AXIS[src],capture=False)
        e.preset=SimpleNamespace(folded=False)
        engines[key]=e
    return engines


def refit(root,src,n,b):
    start=perf_counter()
    data=read_only(root,src)
    read_s=perf_counter()-start
    count=len(data)
    if count%b:
        raise ValueError("use a common batch factor")
    t=perf_counter()
    engines=gates(src,n,b)
    # The common Jacobian lives on the null stream. Synchronize before every
    # handoff to independent solver streams and when returning to reductions.
    sums={k:cp.zeros((6,n,n//2+1),cp.float64) for k in KINDS}
    cp.cuda.runtime.deviceSynchronize()
    setup_s=perf_counter()-t
    t=perf_counter()
    for i in range(0,count,b):
        v,w=triple(cp.asarray(data[i:i+b]),n)
        cp.cuda.Stream.null.synchronize()
        for key,e in engines.items():
            with e.stream:
                y=bracket(e,v)
                sums[key]+=contraction(v,w,y)
                e.stream.synchronize()
    values={m:group(n,count,a.get()) for m,a in sums.items()}
    solve_s=perf_counter()-t
    for e in engines.values():
        e.close()
    out={}
    for m,a in values.items():
        gain,d,ctr,tilt,scale=fit(a)
        out[m]=dict(gain=gain,extra=d,center=ctr,slope=tilt,limited=int((scale<1.).sum()))
        if m=="joint":
            g,r=coefficients(a.sum(axis=-1),"flux")
            out["flux"]=dict(gain=g,extra=r,center=ctr,slope=np.zeros_like(tilt),limited=0)
    elapsed=perf_counter()-start
    def equiv(p):
        return (p/(1.5*n))**2*np.log(p)/np.log(1.5*n)
    N=data.shape[-1]
    training=count*(equiv(N)+5*equiv(1.5*N)+5+9+9*equiv(25*n/16))
    # Batch(capture=False) still runs one complete five-stage warm-up per
    # engine. Include these transforms even though its fields are all zero.
    warmup=b*(25+29+29*equiv(25*n/16))
    times=dict(src=src,n=n,samples=count,batch=b,read_s=read_s,setup_s=setup_s,
            solve_s=solve_s,total_s=elapsed,training_fft=training,warmup_fft=warmup,
            units=training+warmup)
    return times,out


def compare(src,n,out):
    rows=[]
    x,y,q,iq=grid(n)[:4]
    a=np.maximum(x,abs(y)).astype(int)
    valid=(a>0)&(a<n//2)
    i=a[valid]
    for m,r in out.items():
        for tilted in ((False,True) if m in KINDS else (False,)):
            g,d=split(src,n,Model(m,128,angular=tilted))
            ag=r["gain"][i]
            ad=r["extra"][i]+tilted*r["slope"][i]*(i*i*iq[valid]-r["center"][i])
            dg=float(np.max(abs(ag-g[valid])))
            dd=float(np.max(abs(ad-d[valid])))
            if max(dg,dd)>1.e-10:
                raise ArithmeticError((src,n,m,tilted,dg,dd))
            rows.append(dict(src=src,n=n,method=m,angular=tilted,max_gain=dg,max_extra=dd))
    return rows


def main(root,out,batch):
    out.mkdir(exist_ok=True,parents=True)
    t=perf_counter()
    device=device_info()
    common_init=perf_counter()-t
    times=[]
    checks=[]
    for src,n in (("kf",64),("case1",128)):
        row,models=refit(root,src,n,batch)
        print(row,flush=True)
        times.append(row)
        checks.extend(compare(src,n,models))
        cp.get_default_memory_pool().free_all_blocks()
    save(out/"calibration_cost.csv",times)
    save(out/"calibration_verification.csv",checks)
    publish(out/"calibration.json",dict(device=device,device_query_s=common_init,
                           source=digest(HERE/"device_fit.py")))
    print("max error",max(r["max_extra"] for r in checks),flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--batch",type=int,default=5)
    main(**vars(p.parse_args()))
