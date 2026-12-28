"""Uniform physical exit stop experiment, both orderings of all literal spectra.
Raw rankings include penalties. Keep per-pair diagnostics and re-aim the shortlist.
"""
from r2_extended import extend
extend()
import numpy as np
import time, sys
from pathlib import Path
from base import G,N,V,load,measure,names
from atlas import transfer
from project import allpairs
from gpu import optimize,grids,merit,cp
from duty import pace


def seeds(reverse):
    if reverse:
        for tag,k in [('r2ron1',168),('r2fcfit',210)]:
            with np.load('models/'+tag+'.npz') as p:
                assert p['s'][k]==11
                yield (tag+str(k),p['z'][k],p['i'][k])
    else:
        for tag in ('r2exit','r2back'):
            z,i,s=load(tag)
            assert s==11
            yield (tag,z,i)


def run(rev,shard,parts,steps=16):
    T=time.monotonic()
    tag='r3rear%d_%d'%(rev,shard)
    bank=list(seeds(rev))
    P=allpairs()[shard::parts,::(-1 if rev else 1)].copy()
    assert np.all((V[P[:,0]]>V[P[:,1]])==rev)
    eps=.00003
    print(cp.cuda.runtime.getDeviceProperties(0)['name'],'shard',shard,parts,'size',len(P),
          'steps',steps,'anchors',[item[0]for item in bank],flush=True)
    Z,C,U=[],[],[]
    size=4096
    for start in range(0,len(P),size):
        i=P[start:start+size]
        s=np.full(len(i),11,np.int32)
        gg=cp.asarray(G[i]);ss=cp.asarray(s)
        x,raw=[],[]
        for nm,z,j in bank:
            assert (V[j[0]]>V[j[1]])==rev
            pace(cp)
            trials=transfer(z,j,i)
            raw.append(merit(grids(cp.asarray(trials),gg,ss,12,eps)[:,0],.09).get())
            x.append(trials)
        select=np.argmin(raw,axis=0)
        v=np.stack(x)[select,np.arange(len(i))]
        z,c=optimize(v,i,s,[(12,.09,steps)],eps=eps,ret=True)
        U.append(select);Z.append(z);C.append(c)
        if start%(6*size)==0:print('block',start,'s',round(time.monotonic()-T,1),'coarse',np.min(c))
    v,c,u=map(np.concatenate,(Z,C,U))
    assert len(v)==len(P) and np.all(np.isfinite(c))
    print('coarse percentiles',np.quantile(c,[0,.0005,.01,.50]),'seeds',np.bincount(u))
    np.savez('models/'+tag+'_coarse.npz',pair=P.astype(np.int16),proxy=c.astype(np.float32),
             anchor=u.astype(np.int8),steps=steps,parts=parts)
    j=np.argsort(c)[:1536]
    s=np.full(len(j),11,np.int32)
    i=P[j]
    z,c=optimize(v[j],i,s,[(8,.28,29),(1,1.,19)],eps=eps,ret=True)
    j=np.argsort(c)[:160]
    i,s=i[j],s[j]
    z,c=optimize(z[j],i,s,[(2,3.,30),(3,8.,18)],eps=eps,ret=True)
    j=np.argsort(c)
    z,i,s,c=(a[j] for a in (z,i,s,c))
    np.savez('models/'+tag+'.npz',z=z,i=i,s=s,c=c)
    for j in range(2):
        r,v,_=measure(z[j],i[j],11,5,eps)
        print(tag,j,'GPU',c[j],'dense',r,'violation',v,*[names[k] for k in i[j]])
    print('total seconds',time.monotonic()-T)


if __name__=='__main__':run(*map(int,sys.argv[1:]))

