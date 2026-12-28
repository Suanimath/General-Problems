"""Exact finite F/C power and longitudinal-focus ratio coordinates.

All lengths are normalized by first glass thickness until the very last
uniform scaling. This generator never changes a catalogue value.
"""
from r2_extended import extend
extend()
from base import G,V,N,load,measure,names,grid
from project import allpairs
from pathlib import Path
import numpy as np
import json,sys


def paraxial(xp,glass,t1,t2,g,c):
    # Last axis is the F, d, C wavelength. Return height and negative
    # reduced slope in the homogeneous air after the second element.
    n=glass[:,0];m=glass[:,1]
    a=1.-t1[:,None]*c[:,0:1]*(n-1.)/n
    p=(n-1.)*(c[:,0:1]-a*c[:,1:2])
    b=a-g[:,None]*p
    v=-p-b*(m-1.)*c[:,2:3]
    A=b+t2[:,None]*v/m
    F=-v-A*(m-1.)*c[:,3:4]
    return a,p,b,A,F


def coordinates(tag):
    z,i,mode=load(tag)
    r,v,state=measure(z,i,mode,5,0.)
    c=state[:4]
    t,g,u=state[4:7]
    a,p,b,A,F=[x[0]for x in paraxial(np,G[i][None],np.array([t]),
                      np.array([u]),np.array([g]),c[None])]
    B=A/F
    vals=np.array([a[1],p[1]*t,g/t,u/t,F[0]/F[2]-1.,B[0]/B[2]-1.])
    return z,i,mode,vals


def physical(xp,glass,coord,f=100.9):
    a,r,g,u,phi,kap=coord.T
    n=glass[:,0];m=glass[:,1]
    p=n[:,1];q=m[:,1]
    c0=(1.-a)*p/(p-1.)
    c1=(c0-r/(p-1.))/a
    y=1.-c0[:,None]*(n-1.)/n
    w=(n-1.)*(c0[:,None]-y*c1[:,None])
    b=y-g[:,None]*w
    ratio=(1.+phi)*(1.+kap)
    d2=(1.-1./m[:,0])*b[:,0]-ratio*(1.-1./m[:,2])*b[:,2]
    c2=((b[:,0]-ratio*b[:,2])/u-w[:,0]/m[:,0]+ratio*w[:,2]/m[:,2])/d2
    v=-w-b*(m-1.)*c2[:,None]
    A=b+u[:,None]*v/m
    d3=(m[:,0]-1.)*A[:,0]-(1.+phi)*(m[:,2]-1.)*A[:,2]
    c3=((1.+phi)*v[:,2]-v[:,0])/d3
    F=-v-A*(m-1.)*c3[:,None]
    t=f*F[:,1]
    B=A/F*t[:,None]
    z=xp.stack((c0*100./t,c1*100./t,c2*100./t,.1*t,.1*t*g,.1*t*u,
                 xp.zeros_like(t),xp.full_like(t,.5),xp.full_like(t,f-100.)),axis=1)
    # Keep raw values for validation. No primary-colour or sign screen here.
    h=xp.stack((c0/t,c1/t,c2/t,c3/t,d2,d3,A[:,1],F[:,1],B[:,0]-B[:,2],
                y[:,1],b[:,1],F[:,0]/F[:,2]-1.,B[:,0]/B[:,2]-1.),axis=1)
    return z,h


def roundtrip():
    tested=[];diff=[]
    for tag in ("plane","nominal","alt11","r2edge","r2exit","r2fit180","r2fit200",
                "r2ron0_0","r2orb0_0","r2orb1_0","r2ron1_0","track150","r2silica"):
        x,i,s,coord=coordinates(tag)
        y,summary=physical(np,G[i][None],coord[None],100.+x[8])
        error=np.max(abs(y[0,:6]-x[:6]))
        assert error<1.e-9
        tested.append(dict(name=tag,parameters=coord.tolist(),max_abs_recovery=float(error)))
        print(tag,"shape",np.round(coord[:4],5),"ratios x1e6",np.round(coord[4:]*1.e6,3),"error",error)
        diff.append(error)
    Path("runs/r2_closure.json").write_text(json.dumps(dict(data=tested,max_error=max(diff)),indent=2)+"\n")


if __name__=="__main__":roundtrip()
