"""Power-preserving principal-plane allocations for the six separated lenses.
Use only at nonzero p, reduced thickness and inversion denominator.
"""
import numpy as np
import q4_core as qc
from pathlib import Path
import sys, json, time
from p4_lock import load_root

def layers(x):
    x=np.asarray(x)
    a=.0065*x[...,0:12:2];b=-.0065*x[...,1:12:2]
    e=x[...,12:23:2]/1.65;g=x[...,13:23:2]
    p=a+b-e*a*b
    return a,b,e,p,e*b/p,e*a/p,g

def transfer(x,mode=0):
    z,G=qc.unpack(x)
    N=G[...,1];E=1.+z[...,0]*0.
    A,B,C,D=E,E*0,E*0,E
    if mode==0:
        for i in range(12):
            n=N[...,i//2]
            w=z[...,i]*.01*(n-1.)*(-1)**i
            C=C-w*A;D=D-w*B
            if i==5:stop=np.stack([A,B],axis=-1)
            if i!=11:
                d=z[...,12+i]/(n if not i%2 else 1.)
                A=A+d*C;B=B+d*D
    else:
        a,b,e,p,l,r,g=layers(x)
        B=B+l[...,0]
        for j in range(6):
            C=C-p[...,j]*A;D=D-p[...,j]*B
            if j==2:stop=np.stack([A+r[...,j]*C,B+r[...,j]*D],axis=-1)
            d=r[...,j]+(g[...,j]+l[...,j+1] if j<5 else 0.)
            A=A+d*C;B=B+d*D
    return np.stack([A,B,C,D],axis=-1),stop

def petzval(x):
    z,G=qc.unpack(x);N=G[...,1]
    return .01*(z[...,0:12:2]-z[...,1:12:2])*(N-1.)/N

def rebuild(x,L,R):
    a,b,e,p,l,r,g=layers(x)
    u=L+R-p*L*R
    z=np.broadcast_to(x,(*u.shape[:-1],43)).copy()
    z[...,0:12:2]=(p*R/u)/.0065
    z[...,1:12:2]=-(p*L/u)/.0065
    z[...,12:23:2]=1.65*u
    z[...,13:23:2]=g+(r[...,:5]-R[...,:5])+(l[...,1:]-L[...,1:])
    return z

def solve(a,p,P):
    # P is the requested sum of face powers = n * Petzval.
    return (P-p)*a/(a*P*p-(P-p))
def repair(x,I,mode='stop',beta=1.,goal=None):
    # Preserve l1, r3, r6 so the total matrix and S6 stay invariant.
    z,g=qc.unpack(x)
    a,b,e,p,l,r,air=layers(x)
    n0=g[...,1];n1=qc.G[I,1]
    P0=(a+b)/n0 if goal is None else goal
    req=(1.-beta)*(a+b)+beta*P0*n1
    if mode=='stop':hold=np.array([1,0,0,0,1,0],bool)
    elif mode=='front':hold=np.array([1,1,0,1,1,0],bool)
    elif mode=='rear':hold=np.array([1,0,0,0,0,0],bool)
    elif mode=='near':
        L=solve(r,p,req);R=solve(l,p,req)
        hold=abs(R-r)<abs(L-l)
        hold[...,0]=1;hold[...,2]=0;hold[...,5]=0
    else:raise ValueError(mode)
    c=np.where(hold,l,r);u=solve(c,p,req)
    L=np.where(hold,c,u);R=np.where(hold,u,c)
    y=rebuild(x,L,R)
    y[...,25:]=qc.h[I].reshape(*I.shape[:-1],18)
    return y
def metric_error(a,b):
    return np.max(abs(a-b)/(1.+abs(b)),axis=-1)

def validate(tag='r5_principal',sample='1200'):
    keys=['f4n1','f4c','p4Long:2','p4Long:7','p4nAfter:19']
    rng=np.random.default_rng(20310)
    tests=[];singles=[]
    for key in keys:
        x,I=load_root(key)
        M,T=transfer(x);M0,T0=transfer(x,1)
        assert np.max(abs(M-M0))<1.e-10 and np.max(abs(T-T0))<1.e-10
        v=rng.choice(qc.catalogue,(int(sample),6))
        for mode in ('front','rear','near','stop'):
            for beta in (0.,.3,1.):
                y=repair(x,v,mode,beta)
                a,b,e,p,l,r,g=layers(x)
                L,R,E,P,o,t,h=layers(y)
                ok=(np.max(abs(y),1)<200.)&(np.min(abs(E),1)>.2)&np.all(np.isfinite(y),1)
                W,Q=transfer(y[ok])
                phi=(1.-beta)*(a+b)/qc.G[v[ok],1]+beta*petzval(x)
                errs=[metric_error(W,M),metric_error(Q,T),metric_error(p,P[ok]),metric_error(petzval(y[ok]),phi)]
                result=np.array([np.max(u,initial=0.)for u in errs])
                assert result.max()<1.e-8 and sum(ok)>0,(key,mode,beta,result,sum(ok))
                ct=E*qc.G[v,1]*(-49.5*M[2])
                fit=ok&(np.min(ct,1)>=2.-1.e-7)&(np.min(h,1)>=-1.e-7)
                tests.append(dict(key=key,mode=mode,beta=beta,n=int(sum(ok)),center=int(sum(fit)),error=result.tolist()))
        if key=='f4n1':
            for j in range(6):
                ids=np.tile(I,(len(qc.catalogue),1));ids[:,j]=qc.catalogue
                for m in ('stop','near'):
                    for beta in (.20,.6,1.):
                        y=repair(x,ids,m,beta)
                        A,V,E,P,L,R,G=layers(y)
                        phi=petzval(y)
                        delta=np.sum(phi-petzval(x),axis=-1)
                        T=E*qc.G[ids,1]*(-49.5*M[2])
                        ok=np.isfinite(y).all(1)&(np.max(abs(y),1)<200.)&(np.min(T,1)>=2.-1.e-7)&(np.min(G,1)>=-1.e-7)
                        ix=np.flatnonzero(ok)
                        singles.append(dict(lens=j+1,kind=m,beta=beta,nominal=len(ix),
                            petzval=float(np.max(abs(delta[ix]),initial=0.))))
        print(key,len(tests),'passing center & spaces',[(t['mode'],t['center'])for t in tests[-12:]if t['beta']==1.],flush=True)
    args=dict(seed=20310,tested=len(tests)*int(sample),trials=tests,singles=singles)
    qc.save('runs/'+tag+'.json',args)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
