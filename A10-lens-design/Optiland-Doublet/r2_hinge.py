"""When BFD is active, solve thickness of the second element from Gaussian transfer."""
import numpy as np
from r2_curvature import SG,SM,actual,spectral,transport,allpairs,evalcpu,NC
from base import V,N,G,names,measure,load,save
from finish import solve,refine
from pathlib import Path
import json
import sys


def back(z,n,bfd=60.00001):
    x=z.copy()
    p,m=n[...,0],n[...,1]
    F=1./(100.+x[...,8])
    a=1.-(p-1.)*.01*x[...,0]*(10.*x[...,3]/p)
    u=-(p-1.)*.01*(x[...,0]-a*x[...,1])
    b=a+u*10.*x[...,4]
    v=u-(m-1)*.01*x[...,2]*b
    A=F*(bfd-.1*x[...,6])
    x[...,5]=m*(A-b)/(v*10.)
    return x


def model(name,step=.0008):
    z,i,s=load(name)
    h=spectral(i)
    ids=np.array([0,1,2,3,4,6])
    def residual(t):
        g=h+SM*t[6:]
        x=z.copy()
        x[ids]+=SG[ids]*t[:6]
        y=transport(x,g[::3],N[i])
        q=back(y,g[::3])
        r,state=evalcpu(q,actual(g),s,3,0.)
        assert abs(state[7]-60.00001)<1.e-7
        return r[:-NC]*1.e3
    zero=np.zeros(12)
    r=residual(zero)
    E=np.eye(12)*step
    p=np.array([residual(d)for d in E]);m=np.array([residual(-d)for d in E])
    J=(p-m)/(2*step)
    H=J@J.T+np.diag((p+m-2*r)@r/(step*step))
    for j,d in enumerate(E):
        for k,e in enumerate(E[:j]):
            v=(residual(d+e)+residual(-d-e)-residual(d-e)-residual(e-d))@r/(4.*step**2)
            H[j,k]+=v;H[k,j]+=v
    g=J@r
    U=-np.linalg.solve(H[:6,:6],H[:6,6:])
    B=H[6:,6:]+H[6:,:6]@U
    a=g[6:]+U.T@g[:6]
    C=r@r
    print(name,'ev',np.linalg.eigvalsh(H[:6,:6]),'transport',np.sqrt(C),'s',s)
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
        return back(transport(x,N[ii],N[i]),N[ii])
    return i,s,predict,seed


def recover(src,slot,out,eps=.00001):
    with np.load('models/'+src+'.npz') as q:
        z,i,s,c=[q[k]for k in ('z','i','s','c')]
    j=np.flatnonzero(s==slot)
    j=j[c[j].argmin()]
    x=solve(z[j],i[j],slot,eps)
    u,v,r=measure(x,i[j],slot,5,eps)
    print('selected',src,'slot',slot,'pair',*[names[k]for k in i[j]],'rms',u,'max residual',v)
    assert u<3. and v<1.e-6
    save(out,x,i[j],slot,k=5,eps=eps)


def scan(out,anchors,n):
    P=allpairs()
    groups=[]
    for name in anchors:
        i,s,predict,seed=model(name)
        pairs=P[:,::-1]if V[i[0]]>V[i[1]]else P
        c=np.empty(len(pairs))
        for k in range(0,len(c),32768):
            sl=slice(k,k+32768)
            c[sl]=predict(pairs[sl])
        j=np.argpartition(c,n)[:n];j=j[np.argsort(c[j])]
        ii=pairs[j]
        z=seed(ii)
        print('best predicted pair',*[names[k]for k in ii[0]],'cost',c[j[0]],'nonpositive',sum(z[:,5]<=0.))
        groups.append((z,ii,np.full(n,s),c[j],np.full(n,name)))
    z,i,s,c,src=map(np.concatenate,zip(*groups))
    np.savez('models/'+out+'.npz',z=z,i=i,s=s,c=c,source=src)


if __name__=='__main__':
    if sys.argv[1]=='recover':
        recover(sys.argv[2],int(sys.argv[3]),sys.argv[4])
    else:scan(sys.argv[1],sys.argv[3:],int(sys.argv[2]))
