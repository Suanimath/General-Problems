"""Exact arithmetic verification of real positive thirteen-node rules.
The trial point and approximate inverse are ordinary binary64 numbers.
The existence and support test uses only rational operations.
"""
from pathlib import Path
import numpy as np
from fractions import Fraction as F
from math import comb
import sys,json,hashlib


def verify(record):
    k,m=record['k'],record['m'];n=k+m
    assert 2*k+m==13 and 2*n+k==20+len(record['fixed'])
    X=list(map(F,record['x']));M=len(X)
    T,W,V=X[:n],X[n:2*n],X[2*n:]+[F(0)]*m
    assert min(X)>0 and max(X)<1
    J=[];res=[];L=[]
    for j in range(4):
        for i in range(8-2*j):
            # Moment of t^i y^(2*j), with v=y^2/t, and pair weights W.
            s=i+j;h=i+2*j;d=[F(0)]*M
            for a,(t,w,v)in enumerate(zip(T,W,V)):
                d[a]=w*s*t**(s-1)*v**j if s else F(0)
                d[n+a]=t**s*v**j
                if a<k and j:d[2*n+a]=w*j*t**s*v**(j-1)
            res.append(sum(u*v for u,v in zip(W,d[n:2*n]))-F(comb(2*j,j),4**j*(i+j+1)))
            # Sum of all entries of the absolute Hessian on the unit box:
            # the monomial has one linear weight times h other factors.
            L.append(n*h*(h+1))
            J.append(d)
    for i,u in record['fixed']:
        d=[F(0)]*M;d[i]=F(1)
        res.append(T[i]-F(u));J.append(d);L.append(0)
    A=[[F(c)for c in row]for row in np.linalg.inv(np.array(J,float))]
    b=max(abs(sum(a*v for a,v in zip(r,res)))for r in A)
    e=max(sum(abs(int(i==j)-sum(a*q for a,q in zip(r,col)))for j,col in enumerate(zip(*J)))
            for i,r in enumerate(A))
    r=F(1,10**11)
    assert min(X)>r and max(X)<1-r
    slope=e+r*max(sum(abs(a)*l for a,l in zip(row,L))for row in A)
    assert slope<1 and b+r*slope<r
    # Verify distinctness by separation in t. Off-axis partners differ by sign.
    sep=min(abs(x-y)for i,x in enumerate(T)for y in T[i+1:])
    assert sep>2*r
    print(k,m,'step',float(b),'linear',float(e),'contract',float(slope),'r',float(r))
    return dict(x=record['x'],k=k,m=m,fixed=record['fixed'],step=str(b),linear=str(e),contraction=str(slope),
                radius=str(r),min_spacing=str(sep),min_parameter=float(min(min(X),1-max(X))),
                max_moment=float(max(map(abs,res))),inverse=[[float(a)for a in row]for row in A])


def run(tag='r3exists7',src='r3sparse7'):
    f=Path('runs/'+src+'.json')
    x=json.loads(f.read_text())
    picks=[max((q for q in x['winners']if q['k']==k),key=lambda q:q['margin'])for k in (6,5)]
    assert len(picks)==2
    info=dict(input=src,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),tests=[verify(row)for row in picks])
    Path('runs/'+tag+'.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

