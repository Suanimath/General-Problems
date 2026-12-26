"""No-history transfer test on the same KF256 starts.

The 35/32 quadrature for N=32 is odd. Use the full complex Fourier plane
for tight/patch and cross-check it against the frozen even-grid version.
"""
import argparse
import json
import sys
import numpy as np
from scipy import fft
from pathlib import Path
from run_kf import (HERE,COUNT,GRIDS,ORIGINS,open_record,lowpass,grid,save,array_id)
from fields import reference,resolved,ngm,score,transfers,geometry,cc
from controls import regularizers
from model import candidate
sys.path.insert(0,str(HERE.parent/"symmetry"))
from phase_grid import predict

OFFLINE=("LL","NGM4","NGM6","tight","patch","patch9","band","aligned","TV","TV_matched")


def axes(n):
    a=fft.fftfreq(n,d=1/n)
    x,y=a[None,:],a[:,None]
    q=x*x+y*y
    iq=np.divide(1.,q,out=np.zeros_like(q),where=q>0)
    return x,y,q,iq


def move(a,n):
    old=a.shape[-1]
    count=(min(n,old)-1)//2
    keys=np.arange(-count,count+1)
    b=np.zeros((*a.shape[:-2],n,n),dtype=np.complex128)
    b[...,keys[:,None],keys[None,:]]=a[...,keys[:,None],keys[None,:]]
    return b


def inverse(a):
    return fft.ifft2(a,norm="forward",workers=1).real


def forward(a):
    return fft.fft2(a,norm="forward",workers=1)


def products(a):
    x,y,_,iq=axes(len(a))
    u,v,w=inverse(np.array([1j*y*iq*a,-1j*x*iq*a,a]))
    return np.array([u*u,u*v,v*v,u*w,v*w])


def low_cost(w,method):
    n=len(w)
    h=n//2
    m=n*(36 if method=="patch9" else 35)//32
    a=forward(fft.irfft2(w,norm="forward",workers=1))
    q=axes(n)[2]
    g=np.exp(-q*(4*np.pi/n)**2/24)
    b=g/np.sqrt(1.+np.minimum(1,q/h**2)/8)
    large=move(a/b,m)
    if method!="tight":
        x,y,d,_=axes(m)
        d=(d/h**2)**.75
        l=2*(1-np.cos(2*np.pi*x/m)*np.cos(2*np.pi*y/m))
        v=np.divide(1.,np.sqrt(l),out=np.zeros_like(l),where=l>1.e-14)
        u=inverse(move(a/g,m)*v*d)
        dx=np.roll(u,(1,1),axis=(0,1))-u
        dy=np.roll(u,1,axis=0)-np.roll(u,1,axis=1)
        r=.5*(dx*dx+dy*dy)
        eps=r.mean()/16
        if eps>0:
            gate=eps/(eps+r)
            p,t=gate*dx,gate*dy
            adj=.5*(np.roll(p,(-1,-1),axis=(0,1))-p+np.roll(t,-1,axis=0)-np.roll(t,-1,axis=1))
            edge=np.maximum(abs(x),abs(y))/h
            inv=v*((edge>=1)&(edge<17/16))/np.maximum(1,d)
            large-=1.25*forward(adj)*inv/np.mean(gate**2)
    return inverse(b*move(forward(products(large)),n))-products(a)


def models(w):
    yield "LL",resolved(w)
    yield "NGM4",ngm(w,2)
    yield "NGM6",ngm(w,3)
    for m in ("tight","patch","patch9"):
        yield m,low_cost(w,m)
    yield "band",candidate(w)
    yield "aligned",predict(w,"aligned")[0]
    for m,t in regularizers(w):
        if m.startswith("TV"):
            yield m,t


def rows(frame,n):
    # A zero-mean vorticity is the common input and reference convention.
    x=np.ascontiguousarray(frame.T,dtype=np.float64)
    x-=x.mean()
    w,truth=reference(x,n)
    w[0,0]=0.
    first=lowpass(frame,n)
    if np.linalg.norm(first-w)>1.e-12*np.linalg.norm(first):
        raise ArithmeticError("different filtered start")
    geom=geometry(first)
    pt=transfers(truth,geom)[0]
    ref=np.zeros_like(pt)
    for m,t in models(first):
        v=score(t,truth,geom)
        pred=transfers(t,geom)[0]
        if m=="LL":
            ref=pred.copy()
        yield dict(model=m,**v,res_cc=cc(pred-ref,pt-ref),
                   res_rel=np.linalg.norm(pt-pred)/np.linalg.norm(pt-ref),
                   sign=np.mean(np.sign(pred)==np.sign(pt)))


def run(root,out):
    x,sha=open_record(root)
    if json.loads((out/"run.json").read_text())["source"]!=sha:
        raise ValueError("inconsistent source")
    result=[]
    for n in GRIDS:
        for i in range(COUNT):
            for t in ORIGINS:
                frame=x[i,t]
                h=array_id(frame)
                records=list(rows(frame,n))
                if [a["model"] for a in records]!=list(OFFLINE):
                    raise ValueError("missing candidate")
                result.extend(dict(n=n,trajectory=i,origin=t,raw=h,**r) for r in records)
            if (i+1)%5==0:
                print(n,i+1,flush=True)
    save(out/"single.csv",result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    run(**vars(p.parse_args()))
