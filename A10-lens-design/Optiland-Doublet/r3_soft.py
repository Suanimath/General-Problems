"""Profiled material search, greedy versus finite temperature.

One physical glass stays fixed, one may visit averages of nearby entries.
Averages are used only as waypoints. Every reported optical design is
reassigned to a literal material pair before nonlinear comparison.
"""
from r2_extended import extend
extend()
from r2_relax import evaluate,space
from base import G,V,N,load,names,unique,NC,measure
from gpu import cp,grids,merit,optimize
from duty import pace
from pathlib import Path
import time,json,sys
import numpy as np

mod=cp.RawModule(code=Path('r3_soft.cu').read_text(),options=('--std=c++17',))
pool=cp.asarray(space[unique])
indices=cp.asarray(unique)


def policy(h,v,H,g,positive,temp,quart):
    n=len(h)
    hit=cp.empty(n,dtype=cp.int32)
    avg=cp.empty((n,5))
    mod.get_function('gibbs')((n,),(128,),(cp.ascontiguousarray(h),cp.ascontiguousarray(v),pool,
                 cp.ascontiguousarray(H),cp.ascontiguousarray(g),np.int32(len(pool)),
                 np.float64(temp),np.float64(quart),np.int32(1 if positive else -1),avg,hit))
    assert int(cp.min(hit))>=0
    return avg,hit


def verify_policy():
    rng=np.random.default_rng(1941)
    sel=unique[np.argsort(V[unique])[5::60]]
    q=space[sel]
    v=space[sel,1]
    b=rng.normal(size=(len(v),3))
    A=rng.normal(size=(len(v),3,3))
    H=A@A.transpose(0,2,1)
    checks=[]
    for higher in (True,False):
        for temp in (0.,.24):
            p,j=policy(*map(cp.asarray,(q,v,H,b)),higher,temp,.062)
            diff=[]
            for k in range(len(q)):
                x=space[unique]-q[k]
                e=np.sum((x@H[k]+2.*b[k])*x,1)+.062*np.sum(x*x,1)**2
                e[x[:,1]*(1 if higher else -1)<=0.]=np.inf
                pick=np.argmin(e)
                assert j[k].item()==pick
                if temp==0.:expected=space[unique[pick]]
                else:
                    w=np.exp(-(e-e.min())/temp)
                    expected=(w@space[unique])/w.sum()
                diff.append(np.max(abs(expected-p[k,:3].get())))
            assert max(diff)<2.e-12
            checks.append(float(max(diff)))
    print('selector validated',checks)
    return checks


def init(anchor,free):
    z,i,s=load(anchor)
    assert s in (10,0,3,11)
    positive=bool(V[i[free]]>V[i[1-free]])
    fixed=unique[np.argsort(V[unique])]
    fixed=(fixed[:-1] if positive else fixed[1:])
    ref=space[i]
    pair=np.zeros((len(fixed),2),int)
    pair[:,1-free]=fixed
    # Abbe ratio of the anchor and proximity of the other two coordinates.
    for a in range(0,len(fixed),192):
        j=fixed[a:a+192]
        h=space[unique]-ref[free]
        v=h[None,:,1]-(space[j,1]-ref[1-free,1])[:,None]
        loss=h[None,:,0]**2+.10*h[None,:,2]**2+.35*v*v
        loss[(V[unique][None,:]-V[j,None])*(1 if positive else -1)<=0.]=np.inf
        pair[a:a+len(j),free]=unique[np.argmin(loss,axis=1)]
    q=np.tile(z,(len(fixed),1))
    q[:,8]=.99995
    ns=N[pair]
    q[:,:2]*=(N[i[0]]-1.)/(ns[:,:1]-1.)
    q[:,2]*=(N[i[1]]-1.)/(ns[:,1]-1.)
    q[:,3:6:2]*=ns/N[i]
    assert len(q)==1500 and np.all((V[pair[:,free]]>V[pair[:,1-free]])==positive)
    return q,pair,np.full(len(q),s,dtype=np.int32),positive


def one(at,pairs,modes,free,positive,soft):
    start=time.monotonic()
    mats=space[pairs].reshape(len(pairs),6)
    u=cp.asarray(np.column_stack((at,mats)))
    sl=slice(9+free*3,12+free*3)
    held=9+(1-free)*3
    s=cp.asarray(modes)
    ratio=cp.ascontiguousarray(u[:,held+1])
    before=grids(cp.asarray(at),cp.asarray(G[pairs]),s,12,1.e-5)[:,0]
    after=evaluate(u,s,12)[:,0]
    err=float(cp.max(cp.abs(before-after)))
    assert err<1.e-7
    metric=cp.diag(cp.array([1.,1.,1.,.28,1.,.28,.3]))
    I3=cp.eye(3)
    rows=[];stats=[]
    n=len(u)
    # Each inner iteration has one 16-way finite-difference call, one true
    # nonlinear trial and one 1501-entry profiled quadratic scan.
    for stage,(k,mu,T,quart,steps) in enumerate([(12,.09,.65,.035,14),(8,.26,.19,.045,15),
                                            (1,.78,.042,.062,12),(2,2.4,.007,.055,9)]):
        lam=cp.full(n,1.e-6 if stage==0 else 1.e-8)
        for it in range(steps):
            pace(cp)
            raw=evaluate(u,s,k,True)
            F=raw[:,0]
            J=raw[:,1:8]
            K=raw[:,sl.start+1:sl.stop+1].copy()
            # Transport the current paraxial matrix under a first-order
            # change of index, both power and reduced thickness.
            nd=1.64+.1*u[:,sl.start]
            cur=[0,1] if free==0 else [2]
            tc=3+2*free
            for j in cur:K[:,0]+=(-.1*u[:,j]/(nd-1.))[:,None]*J[:,j]
            K[:,0]+=(.1*u[:,tc]/nd)[:,None]*J[:,tc]
            f=F.copy()
            scale=cp.where(f[:,-NC:]>0.,mu,0.)
            f[:,-NC:]*=scale
            J[:,:,-NC:]*=scale[:,None,:]
            K[:,:,-NC:]*=scale[:,None,:]
            Jt=J.transpose(0,2,1)
            Kt=K.transpose(0,2,1)
            M=J@Jt+lam[:,None,None]*metric
            U=J@Kt
            mat=cp.linalg.solve(M,cp.concatenate((J@f[:,:,None],U),axis=2))
            UK=U.transpose(0,2,1)@mat
            H=(K@Kt-UK[:,:,1:]+(.025*lam[:,None,None]+2.e-9)*I3)*1.e6
            grad=((K@f[:,:,None])[:,:,0]-UK[:,:,0])*1.e6
            temp=T*(1.-.64*it/steps) if soft else 0.
            avg,pick=policy(u[:,sl],ratio,H,grad,positive,temp,quart)
            def transfer(h):
                change=h-u[:,sl]
                x=u.copy()
                x[:,:7]-=mat[:,:,0]+(mat[:,:,1:]@change[:,:,None])[:,:,0]
                n2=1.64+.1*h[:,0]
                for j in cur:x[:,j]*=(nd-1.)/(n2-1.)
                x[:,tc]*=n2/nd
                x[:,sl]=h
                return x
            if it==steps-1:
                trial=transfer(pool[pick])
                p=pairs.copy()
                p[:,free]=unique[pick.get()]
                assert np.all((V[p[:,free]]>V[p[:,1-free]])==positive)
                rows.append((trial[:,:9].get(),p,modes.copy(),np.full(n,stage)))
                eff=float(cp.median(avg[:,3]))
                stats.append((stage,steps,k,eff))
            t=transfer(avg[:,:3])
            initial=merit(F,mu)
            tr=merit(evaluate(t,s,k)[:,0],mu)
            accept=tr<initial
            u=cp.where(accept[:,None],t,u)
            lam=cp.clip(lam*cp.where(accept,.41,3.8),2.e-12,.003)
        print('stage',stage,'soft',soft,'free',free,'secs',round(time.monotonic()-start,2),
              'effective',round(eff,2),'accepted',float(cp.mean(accept)),'diagnostic um',float(cp.sqrt(cp.minimum(initial,tr)).min()*1.e3))
    return [np.concatenate(x)for x in zip(*rows)],stats,err

def run(tag,anchor,free,soft,n=1500):
    print(cp.cuda.runtime.getDeviceProperties(0)['name'],tag,anchor,free,soft)
    errs=verify_policy()
    z,i,s,pos=init(anchor,free)
    sl=np.arange(n)*len(z)//n
    (Z,I,S,stage),stats,check=one(z[sl],i[sl],s[sl],free,pos,soft)
    assert np.all(np.isfinite(Z))
    np.savez('models/'+tag+'_seeds.npz',z=Z,i=I,s=S,stage=stage,start_i=i[sl])
    doc=dict(source=anchor,free=int(free),finite_temperature=bool(soft),n=int(len(sl)),
             distinct_real_pairs=len(np.unique(I,axis=0)),diagnostics=stats,
             selector_max_disagreement=max(errs),transfer_max_disagreement=check,
             calls_per_trajectory=17*sum(r[1]for r in stats),real_projections=len(Z))
    Path('runs/'+tag+'.json').write_text(json.dumps(doc,indent=2)+'\n')
    print(doc['real_projections'],doc['distinct_real_pairs'])


if __name__=='__main__':run(*sys.argv[1:3],*map(int,sys.argv[3:]))

