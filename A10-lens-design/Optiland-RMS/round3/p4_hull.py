"""Adaptive partitioning of refractive-index triples under nonlinear refraction.
A local solution of a relaxation is not a global bound.
"""
import os,sys,time
os.environ['SLOT']='11'
from q4_tune import *
from scipy.spatial import ConvexHull,cKDTree
from scipy.linalg import cho_factor,cho_solve
from functools import lru_cache

base,record,conf=baseline('fixed2')
ordinary=catalogue[h[catalogue,2]>-.30]
rare=catalogue[h[catalogue,2]<=-.30]
branches=np.load('models/hullroot.npz')
def local_orders():
    a=np.argsort(branches['c']);return np.r_[-1,a[:9]]
@lru_cache(maxsize=1024)
def planes(ids):
    z=h[np.array(ids)]
    center=np.mean(z,axis=0)
    P,S,U=np.linalg.svd(z-center,full_matrices=False)
    k=np.sum(S>1.e-10)
    V=np.linalg.qr(U[:k].T,mode='complete')[0].T
    if k==0:return np.r_[np.eye(3),-np.eye(3)],np.r_[center,-center]
    if k==1:N=np.r_[V[:1],-V[:1]]
    else:
        eq=ConvexHull((z-center)@V[:k].T).equations
        N=eq[:,:k]@V[:k]
    if k<3:N=np.vstack((N,V[k:],-V[k:]))
    N=np.unique(N.round(10),axis=0)
    return N,(z@N.T).max(axis=0)
def space(catalogs):
    free=np.r_[geoid,25+np.flatnonzero(np.repeat([len(c)>1 for c in catalogs],3))]
    A=[];b=[]
    for k,sets in enumerate(catalogs):
        if len(sets)<2:continue
        N,t=planes(tuple(int(i)for i in sets))
        M=np.zeros((len(t),43));M[:,25+3*k:28+3*k]=-N
        A.append(M);b.append(t)
    return free,(np.vstack(A) if A else np.zeros((0,43))),(np.hstack(b)if b else np.empty(0))

def dualrow(H,q,G,s,eta,cert=False):
    """Nonnegative dual with constraint generation. Trial costs use all rows."""
    L=cho_factor(H,check_finite=False)
    d0=-cho_solve(L,q,check_finite=False)
    b=s+G@d0
    d=d0;u=b.copy();idx=np.empty(0,dtype=int);lam=np.empty(0)
    shift=1./(eta*eta)
    for iteration in range(14):
        if idx.size:u[idx]=1.
        bad=np.flatnonzero(u < -1.e-10)
        if not len(bad):break
        if len(bad)>12:bad=bad[np.argpartition(u[bad],11)[:12]]
        idx=np.r_[idx[lam>1.e-10],bad]
        if len(idx)>88:idx=idx[-88:]
        P=G[idx]
        W=cho_solve(L,P.T,check_finite=False)
        lam=dual(np.ascontiguousarray(P@W),np.ascontiguousarray(b[idx]),shift)
        d=d0+W@lam
        u=s+G@d
    if cert:
        mm=np.zeros(len(s));mm[idx]=lam
        check=s+G@d+mm*shift
        return d,mm,np.array([np.linalg.norm(H@d+q-G.T@mm,np.inf),min(check),max(abs(mm*check)),iteration+1])
    return d


def init(start):
    if start<0:
        x=base.copy();i=record.copy()
    else:
        x=branches['x'][start].copy();i=branches['I'][start].copy()
    return x,i
def prior(i):
    return tuple([(int(j),) for j in i[:2]]+[tuple(ordinary.tolist())]*4)
def objective(r,s,eta):
    w=np.minimum(s,0.)
    return r@r+eta**2*(w@w)
@lru_cache(5)
def rays(k):return CPU(conf,k)
def route(cost='short'):
    return {'test':[(7,3.,75),(13,40.,55)],'short':[(4,2.5,26),(7,12.,23)],
            'main':[(4,2.,42),(7,10.,32),(13,60.,25)],'high':[(7,8.,48),(13,60.,36),(14,250.,24)]}[cost]
def optimize(x0,sets,phases,initial=1.e-3,report=False,prox=None,*,provider=None,omit=()):
    cols,M,b=space(sets)
    if len(omit):cols=np.setdiff1d(cols,omit)
    A=M[:,cols]
    x=x0.copy()
    for k,t in enumerate(sets):
        if len(t)==1:x[25+3*k:28+3*k]=h[t[0]]
    weights=metric[cols].copy()
    logs=[]
    for k,eta,steps in phases:
        fun=(provider or rays)(k);update=True;lm=initial;success=0;tol=0
        for j in range(steps):
            if update:
                ans=fun(x,44,4)
                if ans is None:return None
                y,u=ans
                J=y[1:][cols]
                G=np.vstack((u[1:][cols].T,A))
                s=np.r_[u[0],b+M@x]
                H=J@J.T;q=J@y[0]
                f=objective(y[0],s,eta)
                if prox is not None:
                    dist=x[25:]-prox[0];f+=prox[1]*(dist@dist)
                    idx=cols>=25;H[idx,idx]+=prox[1]
                    q[idx]+=prox[1]*dist[cols[idx]-25]
                if not np.isfinite(f) or f>1.e8:return None
            K=H+np.diag(lm*weights**2)
            d=dualrow(K,q,G,s,eta)
            z=x.copy();z[cols]+=d
            ans=fun(z,1,4)
            nxt=1.e99
            if ans is not None:
                v,w=ans
                nxt=objective(v[0],np.r_[w[0],b+M@z],eta)
                if prox is not None:nxt+=prox[1]*np.sum((z[25:]-prox[0])**2)
            update=nxt<f
            if update:
                tol=tol+1 if f-nxt<1.e-10 else 0
                x=z;lm=max(1.e-9,lm*.40);success+=1
                if tol>=3:break
            else:
                lm*=5.
                if lm>2.e7:break
        ans=fun(x,1,4)
        if ans is None:return None
        r,u=ans;s=np.r_[u[0],b+M@x]
        logs.append((j+1,success,np.linalg.norm(r[0]),min(s),np.sqrt(objective(r[0],s,eta))))
    if report:print('stages',np.round(logs,9),flush=True)
    return x,logs[-1][-1],logs

if __name__=='__main__':
    for j in local_orders():
        now=time.monotonic();x,i=init(j)
        data=optimize(x,prior(i),route('test'),report=True)
        if data is None:print('invalid',j);continue
        d,y=data[:2]
        z=d[31:].reshape(4,3);e,p=cKDTree(h[ordinary]).query(z)
        print(j,desc(i[:2]),round(float(y),9),'distances',e.round(4),desc(ordinary[p]),'time',time.monotonic()-now)
        np.savez('models/p4relax'+str(j)+'.npz',x=d,score=y,order=j)

