"""Resolve exact finite-pupil ray energy by symmetry and partial dispersion."""
from r2_extended import extend
extend()
from base import grid,G,NC,evalcpu,names,load
import numpy as np
from pathlib import Path
import json,csv,sys

NT={12:3,8:4,1:5,2:6,3:10,4:16,5:32}


def basis(s):
    wave=np.array([[1.,1.,1.],[2.-s,2.*s-1.,-1.-s],[s,-1.,1.-s]])
    E=np.array([[1.,1.,1.],[-5.,-2.,7.],[3.,-4.,1.]])
    O=np.array([[1.,0.,0.],[0.,1.,2.],[0.,-2.,1.]])
    for A in (wave,E,O):
        A/=np.linalg.norm(A,axis=1,keepdims=True)
        assert np.max(abs(A@A.T-np.eye(3)))<5.e-16
    return wave,E,O


def cpu_transform(raw,g,k):
    nt=NT[k];n=len(grid(k)[0])
    R=raw.reshape(3,3,n,2).copy()
    s=np.mean((g[:,1]-g[:,2])/(g[:,0]-g[:,2]))
    W,E,O=basis(s)
    mass=np.zeros((2,3,3))
    for a in range(1,n-2):
        b=a+nt-1-2*((a-1)%nt)
        if b<a:continue
        for dim in (0,1):
            u=R[:,:,a,dim];v=R[:,:,b,dim]*(-1. if dim else 1.)
            d=E@(u if a==b else (u+v)/np.sqrt(2.))@W.T
            f=O@(u if a==b else (u-v)/np.sqrt(2.))@W.T
            if a!=b or not dim:
                R[:,:,a,dim]=d
                mass[0]+=d*d
            if a!=b or dim:
                R[:,:,b,dim]=f
                mass[1]+=f*f
    return R.ravel(),mass


def classify(tag):
    z,i,s=load(tag)
    assert s==10
    spectra=G[i]
    x=evalcpu(z,i,s,5,0.)[0][:-NC]
    y,mass=cpu_transform(x,spectra,5)
    assert abs(mass.sum()-x@x)<1.e-16 and abs(y@y-x@x)<1.e-16
    assert np.max(mass[1,0])<1.e-29
    score=json.loads(Path('models/'+tag+'.report.json').read_text())['score']
    assert abs((x@x)*2500.-score)<5.e-11
    amount=mass*1.e6
    rows=[]
    for pos,field in enumerate(['E0','E2','E4','O0','O1','O3']):
        for idx,wave in enumerate(['mean','dispersion','secondary']):
            v=amount.reshape(6,3)[pos,idx]
            rows.append(dict(name=tag,mode=field,spectrum=wave,variance_um2=float(v),fraction=float(v/amount.sum())))
    print(tag,'RMS um',np.sqrt(amount.sum()),'variance um2',np.round(amount.reshape(6,3),6))
    return rows


def report(tags):
    rows=[r for tag in tags for r in classify(tag)]
    with Path('runs/r2_parity.csv').open('w')as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


if __name__=='__main__':report(sys.argv[1:])
