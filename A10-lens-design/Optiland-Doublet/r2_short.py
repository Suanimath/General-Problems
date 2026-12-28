"""Comparison with both the back-focus and package-length limits active."""
from r2_track import allpairs,load,measure,refine,transport,SG,SM,spectral,N,V,names,evalcpu,NC,save
from r2_curvature import actual
from pathlib import Path
import numpy as np
import sys,time


def eliminate(z,n,ttl,bfd):
    """Solve second thickness and entrance curvature at both active surfaces."""
    x=z.copy()
    p,m=n[...,0],n[...,1]
    f=100.+x[...,8]
    t,g=10.*x[...,3],10.*x[...,4]
    a=1.-(p-1.)*.01*x[...,0]*t/p
    u=-(p-1.)*.01*(x[...,0]-a*x[...,1])
    b=a+u*g
    target=(bfd-.1*x[...,6])/f
    t2=ttl-bfd-g-t
    x[...,5]=.1*t2
    v=m*(target-b)/t2
    x[...,2]=100.*(u-v)/(b*(m-1.))
    return x


def hessian(z,i,s,ttl,bfd,step=.00045):
    ids=np.array([0,1,3,4,6])
    h=spectral(i)
    def residual(t):
        g=h+SM*t[5:]
        x=z.copy();x[ids]+=SG[ids]*t[:5]
        x=transport(x,g[::3],N[i])
        x=eliminate(x,g[::3],ttl,bfd)
        y,r=evalcpu(x,actual(g),s,2,0.)
        assert abs(sum(r[4:8])-ttl)<1.e-7 and abs(r[7]-bfd)<1.e-7
        return y[:-NC]*1.e3
    zero=np.zeros(11);r=residual(zero)
    D=np.eye(11)*step
    p=np.array([residual(q)for q in D]);m=np.array([residual(-q)for q in D])
    J=(p-m)/(2.*step)
    H=J@J.T+np.diag((p+m-2.*r)@r/step**2)
    for a,d in enumerate(D):
        for b,e in enumerate(D[:a]):
            dy=(residual(d+e)+residual(-d-e)-residual(d-e)-residual(e-d))/(4.*step*step)
            H[a,b]+=r@dy
            H[b,a]=H[a,b]
    M=H[:5,:5]
    damping=max(0.,.0025-np.linalg.eigvalsh(M)[0])
    U=-np.linalg.solve(M+damping*np.eye(5),H[:5,5:])
    K=H[5:,5:]+H[5:,:5]@U
    grad=J@r;g=grad[5:]+U.T@grad[:5]
    print("base",np.linalg.norm(r),"min eigenvalue",np.linalg.eigvalsh(M)[0])
    def predict(ii):
        d=(spectral(ii)-h)/SM
        val=r@r+2.*(d@g)+np.sum(d*(d@K),axis=1)
        dist=np.sum((d*np.array([.52,.69,.32,.52,.69,.32]))**2,axis=1)
        geodist=np.sum((d@U.T)**2,axis=1)
        return val+.0023*dist**2+.00015*geodist**2
    def seed(ii):
        x=np.tile(z,(len(ii),1))
        d=(spectral(ii)-h)/SM
        x[:,ids]+=(d@U.T)*SG[ids]
        x=transport(x,N[ii],N[i])
        return eliminate(x,N[ii],ttl,bfd)
    return predict,seed


def run(src,out,height,n,requested=None):
    z,i,s=load(src)
    eps=.01
    if requested is not None:s=requested
    elif s==3 and measure(z,i,s)[2][3]<0.:s=11
    target=height-.002
    # Continue in the packaging bound to avoid jumping across a fold.
    total=sum(measure(z,i,s)[2][4:8])
    for length in [*np.arange(total-5.,target,-5.),target]:
        z=refine(z,i,s,2,eps,55,track=length)
    z=refine(z,i,s,3,eps,34,track=target)
    r,v,state=measure(z,i,s,5,eps)
    ttl=sum(state[4:8]);bfd=state[7]
    print("anchor",src,"slot",s,"rms",r,"limit",target,"ttl",ttl,"bfd",bfd,"violation",v)
    assert v<1.e-5 and ttl<target+.00001
    predict,seed=hessian(z,i,s,ttl,bfd)
    pairs=allpairs()
    if V[i[0]]>V[i[1]]:pairs=pairs[:,::-1]
    costs=np.empty(len(pairs))
    for k in range(0,len(costs),32768):
        sl=slice(k,k+32768)
        costs[sl]=predict(pairs[sl])
    j=np.argpartition(costs,1024)[:1024];j=j[np.argsort(costs[j])]
    ii=pairs[j]
    X=seed(ii)
    y=np.array([measure(x,pair,s,1,eps)[:2]for x,pair in zip(X,ii)])
    ordered=np.argsort(y[:,0]+1.e3*np.maximum(0.,y[:,1]))
    choose=np.unique(np.r_[np.arange(n),ordered[:n]])
    rows=[(r,i,z)]
    for a in choose:
        pair=ii[a]
        if np.min(X[a,3:6])<-.1:continue
        u=refine(X[a],pair,s,1,eps,42,track=target)
        err,viol,arr=measure(u,pair,s,2,eps)
        if err<3.*r and viol<.02 and sum(arr[4:8])<target+.25:
            rows.append((err,pair,u))
    rows.sort(key=lambda q:q[0])
    print("physical trials",len(choose),"accepted",len(rows)-1)
    finalists=[]
    for r0,pair,u in rows[:9]:
        for g,nit in ((2,40),(3,27)):
            u=refine(u,pair,s,g,eps,nit,track=target)
        err,viol,arr=measure(u,pair,s,4,eps)
        if viol<1.e-7 and sum(arr[4:8])<target+1.e-6:finalists.append((err,pair,u))
    finalists.sort(key=lambda q:q[0])
    err,pair,u=finalists[0]
    u=refine(u,pair,s,4,eps,26,track=target)
    err,v,arr=measure(u,pair,s,5,eps)
    print("selected",out,err,"ttl",sum(arr[4:8]),"bfd",arr[7],"violation",v,*[names[k]for k in pair])
    assert v<1.e-7 and sum(arr[4:8])<target+1.e-6
    save(out,u,pair,s,k=5,eps=eps)
    np.savez("models/"+out+"_shortlist.npz",count=len(costs),anchor=z,reference=i,slot=s,
             shortlist=ii,z=X,pred=costs[j],ray=y,entering=choose,
             final_z=np.stack([q[2]for q in finalists]),final_i=np.stack([q[1]for q in finalists]),
             final_rms=np.array([q[0]for q in finalists]))


if __name__=='__main__':run(*sys.argv[1:3],*map(int,sys.argv[3:]))
