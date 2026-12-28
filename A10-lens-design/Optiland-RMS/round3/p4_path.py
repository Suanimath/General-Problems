"""Segmented material continuation and nonlinear ray checks, after F,d,C
Schur proposals. Internal spectral points are never submitted.
"""
from p4_ablation import *
from p4_switch import Switch
from q4_tune import geoid,metric,dual,tune
from scipy.linalg import cho_factor,cho_solve

def hop(x,goal,fn,w,limit=1.):
    # Solve the geometry QP with prescribed spectral increment at every
    # interpolated optical system. Use true ray Jacobians, allowing contacts
    # to enter or leave. GN approximation between exact anchors.
    v=fn(x,44,4)
    if v is None:return None
    r,c=v;dz=goal-x[25:]
    J=r[1:][geoid];A=c[1:][geoid].T
    g=r[0]+dz@r[26:]
    s=c[0]+dz@c[26:]
    H=J@J.T;q=J@g
    reg=1.e-4
    for i in range(6):
        K=H+np.diag(reg*metric[geoid]**2)
        W=cho_solve(cho_factor(K),np.column_stack((-q,A.T)))
        u=W[:,0];P=W[:,1:]
        lam=dual(A@P,s+A@u,1./(w*w))
        d=u+P@lam
        if max(abs(d)*metric[geoid])<limit:break
        reg*=10.
    y=x.copy();y[geoid]+=d;y[25:]=goal
    if fn(y,1,4) is None:
        y=x.copy();y[25:]=goal
    return y

def choose(p,bank,k):
    ids=bank['I'];a=bank['a']
    pattern=(ids!=p['I'])@(2**np.arange(6))
    good=np.isfinite(a[:,1])
    dn=diff(p,ids)
    cost=dn@p['r']+.5*np.sum((dn@p['R'])*dn,axis=1)
    ix=list(np.argsort(cost)[:k*3]);ix+=list(np.argsort(a[:,1])[:k*3])
    near=np.flatnonzero((cost<0)&(a[:,2]<3.))
    ix.extend(near[np.argsort(cost[near])[:max(18,k*4)]])
    for i in np.unique(pattern):
        valid=np.flatnonzero((pattern==i)&good)
        if len(valid):
            for y in (a[:,1],cost+np.minimum(a[:,2],6.)**2*3.e-6):
                ix.extend(valid[np.argsort(y[valid])[:k]])
    return np.array(list(dict.fromkeys(ix)),int),cost


def trace_selection(source,tag,k='3',parts='7'):
    file=dict(np.load('models/'+source+'.npz'))
    p=get(str(file['source']))
    w=Switch(p,float(file['reg']))
    kk=int(parts);cfg=p['cfg'];I=p['I']
    ids=file['I'];a=file['a']
    ix,orig=choose(p,file,int(k))
    N=len(ix);Z=np.full((N,kk+1,43),np.nan);rms=np.full((N,kk+1),np.nan);sl=np.full((N,kk+1,40),np.nan)
    cheap,mid,hi,large=(CPU(cfg,j)for j in (4,7,13,14))
    base=pack(np.array(cfg['z']),G[I]);t0=time.monotonic()
    score=np.full((N,2),np.inf)
    def checkpoint():
        np.savez('models/'+tag+'.npz',ids=ids[ix],idx=ix,source=source,I0=I,points=Z,slacks=sl,rms=rms,
            endpoint=score,orig_dM=orig[ix],switch_dM=a[ix,1],knots=np.linspace(0.,1.,kk+1))
    print('items',N,'knots',kk+1,flush=True)
    for j,u in enumerate(ix):
        ii=ids[u];dG=G[ii]-G[I]
        X=base.copy()
        for b in range(kk+1):
            t=b/kk
            if b:
                goal=coord(G[I]+dG*t).ravel()
                if b==1:
                    part=w.compute(dG.ravel()*t)
                    dz=part[1] if np.isfinite(part[0][1]) else p['Z']@(dG.ravel()*t)
                    z=np.array(cfg['z'])
                    z[1:23]+=dz[:22]*S[:22];z[24]+=dz[22]*S[22]
                    Y=pack(z,G[I]+dG*t)
                    if max(abs(dz))>1. or cheap(Y,1,4)is None:Y=hop(X,goal,mid,20.)
                else:Y=hop(X,goal,mid,20.)
                if Y is None:break
                X=Y
                X,cv=tune(X,mid,w=24.,steps=27,it=4)
                if cv>.40 or not np.isfinite(cv):
                    X,cc=tune(Y,cheap,w=2.,steps=35,it=4)
                    X,cv=tune(X,mid,w=19.,steps=31,it=4)
                if cv>.5:break
                X,cv=tune(X,hi,w=95.,steps=17,it=4)
                if b==kk:X,cv=tune(X,large,w=480.,steps=22,it=4)
            out=large(X,1,4)
            if out is None:break
            rr,ss=out
            Z[j,b]=X;sl[j,b]=ss[0];rms[j,b]=np.sqrt(rr[0]@rr[0])
            if b==kk:
                assert np.max(abs(X[25:]-coord(G[ii]).ravel()))<1.e-10
                score[j]=measure(unpack_fixed(X,ii),ii,cfg,14)
        if j<5 or j%12==0 or score[j,0]<min(.1705,np.min(score[:j,0],initial=np.inf)):
            print('path',j,u,orig[u],a[u,1],rms[j].round(7).tolist(),score[j],desc(ii),'seconds',time.monotonic()-t0,flush=True)
        if j%16==0:checkpoint()
    checkpoint()
    print('best',np.min(score[:,0]),'complete',np.isfinite(score[:,0]).sum(),'elapsed',time.monotonic()-t0)
if __name__=='__main__':trace_selection(*sys.argv[1:])

