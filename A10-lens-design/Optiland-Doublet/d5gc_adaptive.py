"""Geometric predictors lifted through the principal-plane inverse.

For each material pair, assemble the exact derivative of the d-line
wave-aberration and the first-row color model by complex-step. Then the
same tangent vector can act in physical coordinates or in six specified
system observables. The second case has a closed quadratic inverse.
"""
from pathlib import Path
import json,sys,time
from collections import Counter
import numpy as np
from r2_extended import extend
extend()
from base import G,unique
from d5gc_chart import existing,key_data
from d5gc_principal import direct
import d5gc_quadratic as conic
import d5gc_block as joint
from d5gc_proposals import pools,candidates

def shape(k,L,f):
    z=np.zeros((len(k),9),dtype=k.dtype)
    n,m=L[:,:,1].T
    z[:,:3]=k[:,:3]*(100/f)/np.column_stack([n-1.,1.-n,m-1.])
    z[:,3:6]=k[:,3:6]*(f/10)*np.column_stack([n,np.ones(len(n)),m])
    z[:,7]=.5;z[:,8]=f-100.
    return z

def sensor(k,L,t):
    a=t['activation']
    y=joint.observables(k,L,a['df'])
    z=shape(k,L,t['f'])
    return y,conic.goal_from(z,L)[0]

def coordinates(k,L,t):
    n=len(k);a=t['activation']
    raw,target=sensor(k,L,t)
    scale=a['tol'];h=1.e-23
    C=(k[:,None]+np.diag(scale)*(1j*h)).reshape(-1,6)
    y,r=sensor(C,np.repeat(L,6,axis=0),t)
    J=(y.imag/h).reshape(n,6,8).transpose(0,2,1)
    K=(r.imag/h).reshape(n,6,6).transpose(0,2,1)
    return raw,target,J,K

def predict(k,L,t,fix_power=False):
    a=t['activation'];n=len(k)
    H=a['H'];scale=a['tol']
    y,s,J,K=coordinates(k,L,t)
    w=np.column_stack([np.ones(n),y-a['origin']])
    hess=J.transpose(0,2,1)@H[1:,1:]@J + a['regularizer']*np.eye(6)
    rhs=-np.einsum('nij,ni->nj',J,w@H[:,1:])
    if fix_power:
        # Tangent in the kernel of the two d power differentials.
        Z=np.zeros((n,8,8));Z[:,:6,:6]=hess
        Z[:,6:,:6]=K[:,:2];Z[:,:6,6:]=K[:,:2].transpose(0,2,1)
        rhs=np.column_stack([rhs,np.zeros((n,2))])
        hess=Z
    step=np.linalg.solve(hess,rhs[:,:,None])[:,:6,0]
    u=np.minimum(1.,1./np.maximum(1.e-15,np.max(abs(step),axis=1)))
    for j in (0,3,4,5):
        u=np.minimum(u,.92*k[:,j]/np.maximum(1.e-20,-step[:,j]*scale[j]))
    dz=step*np.maximum(u[:,None],0.)
    ds=np.einsum('nij,nj->ni',K,dz)
    if fix_power:
        assert np.max(abs(ds[:,:2]),initial=0.)<1.e-9
        ds[:,:2]=0.
    return s,ds,dz*scale

def lift(t,P,batch,mode='both',fix_power=False):
    assert mode in ('direct','conic','both')
    L=G[P];n=len(P)
    k=np.broadcast_to(t['activation']['opt'],(n,6))
    S,ds,dk=predict(k,L,t,fix_power)
    alphas=(1.,.25,.0625)
    alpha=np.repeat(alphas,n)[:,None]
    idx=np.tile(np.arange(n),len(alphas))
    q=Counter(algebraic_jacobians=n,model_evaluations=7*n)
    if mode in ('direct','both'):
        shape0=shape(k[idx]+alpha*dk[idx],L[idx],t['f'])
        for j,row in enumerate(shape0):
            batch[idx[j]].append((30+j//n,row.copy()))
        q['tangent_direct']=len(idx)
    if mode in ('conic','both'):
        R=S[idx]+alpha*ds[idx]
        f=np.full(len(idx),t['f'])
        row,branch,y,z,info=conic.solve(L[idx],R,f)
        for u,j in enumerate(row):
            batch[idx[j]].append((40+int(j//n),z[u].copy()))
        q.update(conics=len(R),conic_regular=info['regular'],conic_real=info['roots'],
                 conic_retained=info['retained'],conic_pairs=len(np.unique(idx[row])))
    return batch,q

def check(tag='d5gc_adaptive'):
    from d5gc_match import check_runtime,save
    check_runtime();out=[]
    for key in ('r3fit90172','r3fit90103','d5_bestApex'):
        t=key_data(key);t['key']=key
        t,rays=joint.load_frame(t);a=t['activation']
        P=candidates(t,pools(unique,t['i'],22511,48),22565,'shuffle')
        K=np.broadcast_to(a['opt'],(len(P),6))
        L=G[P]
        Z=shape(K,L,t['f'])
        assert np.max(abs(Z-joint.physical(a['opt'],L,t['f'])))<1.e-11
        # Analytic complex-step check against a centered random displacement.
        raw,target,J,H=coordinates(K,L,t)
        d=np.random.default_rng(27469).uniform(-1.,1.,size=K.shape)
        e=2.e-5;delta=d*a['tol'][None]*e
        plus=sensor(K+delta,L,t);minus=sensor(K-delta,L,t)
        errs=[]
        for i,M in enumerate([J,H]):
            lhs=(plus[i]-minus[i])/(2*e)
            rhs=np.einsum('nij,nj->ni',M,d)
            err=np.max(abs(lhs-rhs)/(1.+abs(rhs)))
            assert err<2.e-7,err
            errs.append(err)
        for cond in (False,True):
            start=time.process_time()
            B,q=lift(t,P,[[]for p in P],fix_power=cond)
            elapsed=time.process_time()-start
            lo=[]
            for rows in B:
                l,r=rows[:3],rows[3:]
                best=[]
                for j,z in l:
                    keep=[(j1,x)for j1,x in r if j1==j+10]
                    best.append(min([float(np.max(abs(x[:6]-z[:6])/(1.+abs(z[:6]))))for _,x in keep],default=np.inf))
                lo.append(best)
            M=np.asarray(lo)
            summary=dict(key=key,fixed_power=cond,pairs=len(P),work=dict(q),cpu_s=elapsed,
                   derivative_errors=errs,matched=np.sum(np.isfinite(M),0).tolist(),
                   match_1pct=np.sum(M<.01,0).tolist())
            print(summary,flush=True)
            out.append(summary)
    save(Path('runs/'+tag+'.json'),dict(rows=out))
if __name__=='__main__':check(*sys.argv[1:])
