"""Paired nonlinear scan of all ordered spectra with the true front tangent stop.

Every catalogue pair receives the same binary64 LM schedule in the first pass.
Two d-line transfer candidates are compared on true rays before the first LM update.
Per-pair files are compact diagnostic records, not claims of official eligibility.
"""
from atlas import transfer
from base import G,V,load,measure,names
from first import grids,optimize,cp,merit
from project import allpairs
from duty import pace
from endpoint_seeds import memory
from pathlib import Path
import numpy as np
import sys,time


def scan(tag,rev,shard,num,steps,pool=None):
    P=(allpairs()if pool is None else pool)[shard::num]
    if rev:P=P[:,::-1].copy()
    starts=('r2orb1_0','r2ron1_0') if rev else ('plane','r2orb0_0')
    anchors=[load(tag)for tag in starts]
    assert all(s==10 and (V[i[0]]>V[i[1]])==bool(rev) for z,i,s in anchors)
    print("GPU",cp.cuda.runtime.getDeviceProperties(0)['name'],"ordered shard",shard,
          "of",num,"size",len(P),"reversed",rev,"LM steps",steps,flush=True)
    eps=.00005
    Z=np.empty((len(P),9));C=np.empty(len(P));seed=np.empty(len(P),dtype=np.int8)
    raw=np.empty((len(P),2))
    start=time.monotonic()
    n=4096
    checkpoint=Path("models")/(tag+"_partial.tmp")
    params=np.array([rev,shard,num,steps,len(P)])
    progress=0
    if checkpoint.exists():
        with np.load(checkpoint) as old:
            assert np.array_equal(params,old['params'])
            progress=len(old['C'])
            Z[:progress]=old['Z'];C[:progress]=old['C'];seed[:progress]=old['seed']
            assert np.array_equal(P[:progress],old['pairs'])
            print('resumed',progress,'of',len(P))
    for a in range(progress,len(P),n):
        sl=slice(a,a+n)
        p=P[sl]
        slots=np.full(len(p),10,dtype=np.int32)
        s=cp.asarray(slots)
        g=cp.asarray(G[p])
        first=[]
        for k,(z,i,_) in enumerate(anchors):
            pace(cp)
            x=transfer(z,i,p)
            assert np.all(x[:,0]>0.)
            f=grids(cp.asarray(x),g,s,12,eps)[:,0]
            raw[sl,k]=cp.sqrt(merit(f,.07)).get()*1.e3
            first.append(x)
        use=raw[sl].argmin(axis=1)
        guess=np.stack(first)[use,np.arange(len(p))]
        seed[sl]=use
        Z[sl],C[sl]=optimize(guess,p,slots,[(12,.07,steps)],eps=eps,ret=True)
        if (a+n)%(n*12)==0 or a+n>=len(P):
            temp=checkpoint.with_suffix('.next.tmp')
            with temp.open('wb')as fp:
                np.savez(fp,params=params,Z=Z[:a+n],C=C[:a+n],seed=seed[:a+n],pairs=P[:a+n])
            temp.replace(checkpoint)
        if a%(n*12)==0:
            print("batch",a,"minimum",np.nanmin(C[sl]),"elapsed",round(time.monotonic()-start,2))
            memory("guarded scan")
    print("chosen anchors",starts,np.bincount(seed),"coarse percentiles",np.quantile(C,[0,.0001,.01,.5]))
    np.savez("models/"+tag+"_coarse.npz",pair=P.astype(np.int16),proxy=C.astype(np.float32),
             seed=seed,anchors=np.array(starts),steps=steps,actual_count=len(P))
    order=np.argsort(C)[:2048]
    p=P[order];s=np.full(len(order),10)
    z,c=optimize(Z[order],p,s,[(8,.28,28),(1,.92,18)],eps=eps,ret=True)
    order=np.argsort(c)[:288];p=p[order];s=s[order]
    z,c=optimize(z[order],p,s,[(2,3.,27),(3,7.,23)],eps=eps,ret=True)
    order=np.argsort(c);p=p[order];z=z[order];s=s[order];c=c[order]
    np.savez("models/"+tag+".npz",i=p,z=z,s=s,c=c)
    for j in range(3):
        r,v,_=measure(z[j],p[j],10,5,eps)
        print("native rank",j,"GPU",c[j],"dense",r,"violation",v,*[names[k]for k in p[j]])
    memory("done")
    print("seconds",round(time.monotonic()-start,2))
    checkpoint.unlink(missing_ok=True)


if __name__=="__main__":
    scan(sys.argv[1],*map(int,sys.argv[2:]))
