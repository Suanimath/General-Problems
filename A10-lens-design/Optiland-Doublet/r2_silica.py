"""Add the fused silica exact catalogue entry and compare both orders."""
from r2_extended import extend
extra=extend()
from base import G,V,N,unique,names,load,measure,save
from project import allpairs
import numpy as np
import time,sys


def migrate(tag,ii):
    z,i,s=load(tag)
    x=np.tile(z,(len(ii),1))
    q=(N[i]-1.)/(N[ii]-1.)
    x[:,:2]*=q[:,:1];x[:,2]*=q[:,1]
    x[:,3:6:2]*=N[ii]/N[i]
    return x,np.full(len(ii),s)


def sample():
    from finish import solve
    x,i,s=load("plane")
    j=i.copy();j[1]=extra[0]
    z,_=migrate("plane",j[None])
    u=solve(z[0],j,s,1.e-5)
    r,v,_=measure(u,j,s,5,1.e-5)
    print("seed",*[names[k] for k in j],"RMS",r,"violation",v)
    assert r<7 and v<1.e-6
    save("r2silica",u,j,s,k=5,eps=1.e-5)
    from r2_official import check
    check("r2silica")


def seeds():
    p=allpairs()
    ii=p[np.any(np.isin(p,extra),axis=1)]
    assert len(np.unique(ii,axis=0))==len(ii)==1500
    print("base",len(p)-len(ii),"added",len(ii))
    trials=[]
    for reverse,anchors in enumerate((("plane","r2orb0_0","r2ron0_0","r2exit"),
                        ("r2orb1_0","r2ron1_0","r2po1_0"))):
        pairs=ii[:,::-1] if reverse else ii
        for tag in anchors:
            z,s=migrate(tag,pairs)
            trials.append((z,pairs,s,np.full(len(z),tag)))
    z,i,s,a=map(np.concatenate,zip(*trials))
    np.savez("models/r2silicastart.npz",z=z,i=i,s=s,source=a)
    print("ordered pairs",len(np.unique(i,axis=0)),"total starts",len(i))


if __name__=="__main__":
    if sys.argv[1]=="seeds":seeds()
    elif sys.argv[1]=="sample":sample()
