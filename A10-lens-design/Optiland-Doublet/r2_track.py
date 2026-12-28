"""Profile the original ray objective at a shorter mechanical length.

This is a second engineering comparison on a restricted feasible set. The
rules do not impose track length. Releasing the cap is tested independently.
"""
from r2_extended import extend
extend()
from r2_curvature import SG,SM,actual,spectral,transport,allpairs
from base import V,N,measure,load,save,names,evalcpu,NC
from finish import refine,solve
from pathlib import Path
import numpy as np
import json,sys,time


def close(z,n,track):
    x=z.copy()
    p,m=n[...,0],n[...,1]
    f=100.+x[...,8]
    t,g=10.*x[...,3],10.*x[...,4]
    a=1.-(p-1.)*.01*x[...,0]*t/p
    u=-(p-1.)*.01*(x[...,0]-a*x[...,1])
    b=a+u*g
    v=u-(m-1.)*.01*x[...,2]*b
    denom=1.+f*v/m
    x[...,5]=(track-t-g-f*b-.1*x[...,6])/(10.*denom)
    return x


def predictor(tag,track,step=.0005):
    z,i,s=load(tag)
    if z[0]>0 and s==0:s=10
    for k,steps in [(2,45),(3,30),(4,18)]:
        z=refine(z,i,s,k,.01,steps,track=track)
    rms,v,a=measure(z,i,s,5,.01)
    ttl=sum(a[4:8]);print('start',tag,'refit',rms,'track',ttl,'v',v,'EFL',a[9])
    assert abs(ttl-track)<1.e-5 and v<1.e-6
    ids=np.array([0,1,2,3,4,6])
    h=spectral(i)
    def residual(t):
        g=h+SM*t[6:]
        x=z.copy();x[ids]+=SG[ids]*t[:6]
        y=transport(x,g[::3],N[i])
        q=close(y,g[::3],track)
        e,r=evalcpu(q,actual(g),s,3,0.)
        assert abs(sum(r[4:8])-track)<1.e-7
        return e[:-NC]*1.e3
    r=residual(np.zeros(12));E=np.eye(12)*step
    p=np.array([residual(d)for d in E]);m=np.array([residual(-d)for d in E])
    J=(p-m)/(2*step)
    H=J@J.T+np.diag((p+m-2*r)@r/(step*step))
    for j,d in enumerate(E):
        for k,e in enumerate(E[:j]):
            v=(residual(d+e)+residual(-d-e)-residual(d-e)-residual(e-d))@r/(4.*step**2)
            H[j,k]+=v;H[k,j]+=v
    g=J@r
    vals=np.linalg.eigvalsh(H[:6,:6])
    damping=max(0.,.0005-vals[0])
    U=-np.linalg.solve(H[:6,:6]+np.eye(6)*damping,H[:6,6:])
    B=H[6:,6:]+H[6:,:6]@U
    a=g[6:]+U.T@g[:6]
    C=r@r
    print("eig",vals,"damping",damping)
    def predict(ii):
        delta=(spectral(ii)-h)/SM
        score=C+2.*(delta@a)+np.sum((delta@B)*delta,axis=1)
        distance=np.sum((delta*np.array([.65,.75,.27,.65,.75,.27]))**2,axis=1)
        dx=delta@U.T
        return score+.0025*distance**2+.0001*np.sum(dx*dx,axis=1)**2
    def seed(ii):
        x=np.tile(z,(len(ii),1))
        dx=((spectral(ii)-h)/SM)@U.T
        x[:,ids]+=dx*SG[ids]
        return close(transport(x,N[ii],N[i]),N[ii],track)
    return i,s,predict,seed,z


def run(label,height,n=18):
    track=height-.002
    pairs=allpairs()
    i,s,predict,seed,z=predictor('track%d'%height,track)
    if V[i[0]]>V[i[1]]:pairs=pairs[:,::-1]
    C=np.empty(len(pairs))
    for a in range(0,len(C),32768):
        sl=slice(a,a+32768)
        C[sl]=predict(pairs[sl])
    raw=np.argpartition(C,1536)[:1536];raw=raw[np.argsort(C[raw])]
    X=seed(pairs[raw])
    Y=np.array([measure(x,k,s,1,.01)[:2]for x,k in zip(X,pairs[raw])])
    c=Y[:,0]+1.e3*np.maximum(0.,Y[:,1])
    selected=np.unique(np.r_[np.arange(n),np.argsort(c)[:n]])
    rows=[]
    print("count",len(C),"selected",len(selected),"baseline",C[np.all(pairs==i,axis=1)][0])
    for j in selected:
        k=pairs[raw[j]]
        v=refine(X[j],k,s,2,.01,nit=45,track=track)
        r,u,a=measure(v,k,s,3,.01)
        if u<1.e-6 and sum(a[4:8])<track+1.e-6:
            rows.append((r,k,v))
    rows.append((measure(z,i,s,3,.01)[0],i,z))
    rows=sorted(rows,key=lambda row:row[0])
    best=None
    for r,k,v in rows[:5]:
        for m,steps in ((3,36),(4,21)):
            v=refine(v,k,s,m,.01,nit=steps,track=track)
        score,u,a=measure(v,k,s,5,.01)
        if u>1.e-8 or sum(a[4:8])>track+1.e-6:continue
        print("finalist",score,u,sum(a[4:8]),*[names[t]for t in k])
        if best is None or score<best[0]:best=score,k,v
    assert best
    val,k,x=best
    save(label,x,k,s,k=5,eps=.01)
    unrestricted=solve(x,k,s,eps=.00001)
    print("released trial",measure(unrestricted,k,s,5,.00001)[:2])
    save(label+'free',unrestricted,k,s,k=5,eps=.00001)
    np.savez('models/'+label+'_shortlist.npz',ii=pairs[raw],x=X,c0=C[raw],ray=Y,
            entering=selected,slot=s,count=len(C),anchor=z,reference=i,
            finalist=np.array([q[0]for q in rows]),z=np.stack([q[2]for q in rows]),
            i=np.stack([q[1]for q in rows]))


if __name__=="__main__":
    run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
