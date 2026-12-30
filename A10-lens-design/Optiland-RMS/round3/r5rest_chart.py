"""Transfer-preserving adjacent-pair edits on the two sides of the real stop."""
from pathlib import Path
import numpy as np
import q4_core as qc
import json,sys,math,hashlib
PAIRS=(0,1,3,4)
S=.0065
def matrix(a,b,c,d,e,f,g):
    # P(d) T(f) P(c) T(g) P(b) T(e) P(a) acting on (height, n*angle).
    A=1-f*(b+c)-b*g*(1-f*c)
    B=e+f-e*f*(b+c)+g*(1-e*b)*(1-f*c)
    C=-b-c+b*c*g
    D=1-e*(b+c)-c*g*(1-e*b)
    A=A-B*a
    return A,B,C-D*a-d*A,D-d*B
def values(x,j):
    z=2*j
    return (S*x[...,z],-S*x[...,z+1],S*x[...,z+2],-S*x[...,z+3],
            x[...,12+z]/1.65,x[...,14+z]/1.65,x[...,13+z])
def vector(x,stop):
    y,u=1.,0.
    for i in range(stop):
        u-=(-1)**i*S*x[i]*y
        y+=x[12+i]/(1.65 if i%2==0 else 1.)*u
    return y,u
def material(q,j,ids):
    out=np.broadcast_to(q,(len(ids),43)).copy()
    out[:,25+3*j:31+3*j]=qc.h[ids].reshape((-1,6))
    return out
def update(y,j,a,b,c,d,e,f,g):
    z=2*j
    y[...,z]=a/S
    y[...,z+1]=-b/S
    y[...,z+2]=c/S
    y[...,z+3]=-d/S
    y[...,12+z]=e*1.65
    y[...,14+z]=f*1.65
    y[...,13+z]=g
    return y
def reconstruct(x,j,ids,b,c,e,f,g,bond,projection):
    # The original mutation.py constrains the output on a single axial ray.
    # The full chart instead preserves all rays at d and therefore principal planes.
    u,v,s,t=matrix(*values(x,j))
    n=qc.G[ids,1]
    n0=20./x[25+3*j:31+3*j:3]
    a0,b0,c0,d0,e0,f0,g0=values(x,j)
    a=a0*(n[:,0]-1)/(n0[0]-1)
    d=d0*(n[:,1]-1)/(n0[1]-1)
    if bond:
        c=-b*(n[:,1]-1)/(n[:,0]-1)
        g=0.*b
        if projection=='full':
            f=(v-e)/(1-e*(b+c))
    elif projection=='full':
        g=(v-e-f+e*f*(b+c))/((1-e*b)*(1-f*c))
    A,B,C,D=matrix(0.,b,c,0.,e,f,g)
    if projection=='axial':
        h,r=vector(x,2*j)
        H,R=u*h+v*r,s*h+t*r
        a=(A*h+B*r-H)/(B*h)
        d=(C*h+D*(r-a*h)-R)/H
    elif projection=='full':
        a=(A-u)/B
        d=(D-t)/B
    elif projection!='none':
        raise ValueError(projection)
    y=material(x,j,ids)
    return update(y,j,a,b,c,d,e,f,g)
def chroma(y,j,ids):
    a,b,c,d,e,f,g=[np.expand_dims(k,-1) for k in values(y,j)]
    n=qc.G[ids]
    h=n[...,0,:];k=n[...,1,:]
    F=(h-1)/(h[...,1:2]-1)
    G=(k-1)/(k[...,1:2]-1)
    return np.stack(matrix(a*F,b*F,c*G,d*G,e*h[...,1:2]/h,f*k[...,1:2]/k,g),-1)
def validate():
    rng=np.random.default_rng(1729)
    out=[]
    for key in ('f4n1','f4c','f4gAlt'):
        x,I,d=qc.baseline(key)
        for j in PAIRS:
            z=2*j
            n=240
            ids=rng.choice(qc.catalogue,size=(n,2))
            p,q,r,s,t,u,v=values(x,j)
            b=q+rng.normal(0,.006,n)
            c=r+rng.normal(0,.006,n)
            e=t*np.exp(rng.normal(0,.06,n))
            f=u*np.exp(rng.normal(0,.06,n))
            g=v+rng.normal(0,.3,n)
            ref=np.array(matrix(*values(x,j)))
            for edge in (False,True):
                for mode in ('axial','full'):
                    y=reconstruct(x,j,ids,b,c,e,f,g,edge,mode)
                    M=np.array(matrix(*values(y,j)))
                    M0=chroma(y,j,ids)[:,1].T
                    assert np.max(np.abs(M-M0)/(1.+abs(M0)))<2.e-12
                    err=M-ref[:,None]
                    if mode=='axial':
                        mm=err.reshape((2,2,-1))
                        err=np.einsum('ikp,k->ip',mm,vector(x,z))
                    if edge:
                        cv,_=qc.unpack(y)
                        assert np.max(abs(cv[:,z+1]-cv[:,z+2]))<3e-12
                        assert not np.any(y[:,13+z])
                    m=float(np.max(abs(err)))
                    assert m<3.e-10,(key,j,mode,edge,m)
                    out.append([key,j,mode,edge,n,m])
    path=Path('r5rest_runs')
    path.mkdir(exist_ok=True)
    qc.save(path/'chart.json',out)
    print('transfer tests',sum(q[-2] for q in out),max(q[-1] for q in out))
if __name__=='__main__':validate()
