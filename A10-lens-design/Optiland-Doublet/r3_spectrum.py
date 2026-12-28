"""Spectrum-adapted basis and homogeneous polynomial family. All
intermediate checks below are rational. Tables store outward enclosures.
"""
from r3_response import *
from base import unique,load
from r2_path import bracket,grid,sine_cosine
import time,sys,numpy as np


def prepare(n,m,A,F):
    s,S=spectrum(n)
    basis=[1/(n[0]-n[2]),s,1/(S-s),n[0]*n[2],n[2]-1,(n[0]-1)*(n[2]-1)]
    # Columns of functions of m; n enters only via the change of basis.
    cols=[]
    for x,a,b in zip(m,A,F):
        M=x-1
        cols.append([1-a,-b/x,a*M/x,a*M,b,a*M*M/x,b*M/x,1-x*a])
    raw=[[v[2],v[0]-v[2],v[1]-v[2]]for v in zip(*cols)]
    return basis,raw


def dual(basis,col):
    idn,s,d,k,a,b=basis
    c,e,h=col
    v=e*idn
    z=(h-s*e)*idn*d
    return v-z,z*k,c-a*v-b*z


def make(n,m,A,F):
    basis,raw=prepare(n,m,A,F)
    x0,x1,k,l,f,ll,ff,a=[dual(basis,u)for u in raw]
    y=[]
    for i,x in enumerate((x0,x1)):
        J=x[2]/k[2]
        G=x[0]-J*k[0];H=x[1]-J*k[1]
        v=[J*h+i*j for h,j in zip(l,f)]
        w=[(1-i)*a+J*b+i*c for a,b,c in zip(l,ll,ff)]
        y.append((G,H,J,v,w))
    def one(i,j):
        r=y[i][3];s=y[j][4]
        T=r[0]*s[2]-r[2]*s[0]
        B=s[1]*r[2]-s[2]*r[1]
        Y=a[0]*B+a[1]*T+a[2]*(s[0]*r[1]-s[1]*r[0])
        return T,B,Y
    G,H,J,V,W=map(list,zip(*y))
    E=[v[2]for v in W];Z=[v[2]for v in V]
    T,B,Y=map(list,zip(one(0,0),[(a+b)/2 for a,b in zip(one(0,1),one(1,0))],one(1,1)))
    return [G,H,J,E,Z,T,B,Y]


def evaluate(forms,x):
    def value(q):
        if len(q)==2:return (1-x)*q[0]+x*q[1]
        return (1-x)**2*q[0]+2*x*(1-x)*q[1]+x*x*q[2]
    G,H,J,E,Z,T,B,Y=map(value,forms)
    C=T*Y+(T-Y)*B
    p=1-x
    assert H*T+G*B==p*Y
    c=[C/(x*E*Y),B*T/(x*E*Y),p*Z/(x*E),J/x]
    return c,x*E*Y**2/(T*C),x*G*E/(p*T),x/p


def build(label,n,m,A,F,f):
    tic=time.monotonic()
    _,ii,_=load('r3focus')
    test=make(n,m,A,F)
    original=origin()
    u=original[3]
    h=u/(1+u)
    x=evaluate(test,h)
    if label=='actual':assert x==original[:4]
    check(x,n,m)
    assert response(*x,n,m)==[tuple(A),tuple(F)]
    count=0
    for i,j in zip(unique[10::31],unique[::-31]):
        nn,mm=[list(map(Q,G[k]))for k in (i,j)]
        if i==j:continue
        v=make(nn,mm,A,F)
        for z in [Q(1,5),h,Q(3,5)]:
            xx=evaluate(v,z)
            assert check(xx,nn,mm)==(tuple(A),tuple(F))
            count+=1
    print('exact inverse checks',label,count)
    basis=[];trip=[];ab=[]
    for i in unique:
        actual=list(map(Q,G[i]))
        b,p=prepare(actual,actual,A,F)
        basis.append([bracket(x).pair()for x in b])
        trip.append([[bracket(x).pair()for x in q]for q in p])
        ab.append((actual[1]-1)/(actual[0]-actual[2]))
    ranks=np.argsort(np.argsort(np.array(ab,dtype=object)))
    assert len(set(ab))==len(ab)
    ix=[int(np.flatnonzero(unique==j)[0]) for j in ii]
    xx,yy,w=grid(16,64)
    nodes=np.column_stack((xx,yy,w/w.sum()))
    angles=np.array([[s.pair()for s in sine_cosine(a)]for a in [0.,1.5,3.]])
    np.savez_compressed('runs/r3_'+label+'_inputs.npz',table=np.array(G[unique]),unique=unique,
             basis=np.array(basis),raw=np.array(trip),ab=ranks.astype(np.int32),
             ref=np.array(ix,dtype=np.int32),ref_x=bracket(h).pair(),f=bracket(f).pair(),
             minx=bracket(2/(2+f)).l,coef=np.array([bracket(u).pair()for q in test for u in q]),
             reference=np.array([float(q)for q in (*x[0],*x[1:])]),
             nodes=nodes,angles=angles,cases=count)
    print('packed',len(basis),'in',time.monotonic()-tic)


if __name__=='__main__':
    for key in sys.argv[1:] or ['actual','projected']:
        build(key,*target({'actual':Q(0),'projected':Q(1)}[key]))
