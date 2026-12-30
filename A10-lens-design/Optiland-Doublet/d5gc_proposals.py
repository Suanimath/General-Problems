"""Catalog-stratified pair lists and optically matched quintic proposals.
All arms draw from the same two per-position pools. One seed controls the
uniform draw and the order of the lists. The two named elements are always
members of their own search domains. Other incumbent records are not injected.
"""
import numpy as np
from d5gc_chart import physical,frame,focus,color,polys,roots5,existing,key_data
from d5gc_target import transfer
from d5gc_buch import scalar_modes,contrast,coefficients,gc_prediction,reference574
from r2_extended import extend
extend()
from base import load,G,V
from d5gc_source import digest
from collections import Counter

def pools(ids,i,seed,size):
    rng=np.random.default_rng(seed)
    split=.5*sum(V[i])
    assert V[i[0]]<split<V[i[1]]
    result=[]
    for j,a in enumerate(i):
        available=ids[(V[ids]<split) if j==0 else (V[ids]>=split)]
        if size==0 or len(available)<=size:
            choice=available
        else:
            # Interleave a local neighborhood with a uniform global draw.
            # The anchor is the unique zero of this distance within the catalog.
            q=((G[available,1]-G[a,1])/.025)**2+((V[available]-V[a])/3.)**2
            near=available[np.argsort(q,kind='stable')[:max(2,size//4)]]
            far=np.setdiff1d(available,near)
            choice=np.r_[near,rng.choice(far,size-len(near),replace=False)]
        assert a in choice
        result.append(rng.permutation(choice).astype(np.int32))
    return result
def workspace(key):
    t=key_data(key)
    assert t['s']==10
    return t
def add_gc(t):
    # Two image planes, three colors, three fields, a tangent stop at z=0.
    # The audit path has an extra nonrefracting stop before the four caps.
    n,m=8,24
    y,GG,C=transfer(t['key'],n,m,pen=(1.,))
    t=dict(t,transfer=y,G=GG,C=C)
    count=2*(n*m+1)*3*3
    matrix=t['frame'];n,m=t['L'][:,1]
    t['goal']=np.array(color(matrix,t['X'],t['Y'],t['L'][None],t['Z'])).ravel()+y[1.]['FC']
    return t,count
def candidates(t,groups,seed,method):
    I,J=groups
    P=np.column_stack([np.repeat(I,len(J)),np.tile(J,len(I))])
    if method=='shuffle':
        return np.random.default_rng(seed+9153).permutation(P)
    if method=='ge':
        return None
    eta=reference574()if method=='angle574'else coefficients()if method!='trad' else None
    ranks=[]
    for j in range(0,len(P),4096):
        rows=P[j:j+4096]
        if method=='buch':s=contrast(t,rows,eta)
        elif method=='projected':s=gc_prediction(t,rows,eta)
        elif method=='thin':
            from d5gc_thin import profile
            s=profile(rows,t['f'])
        else:s=scalar_modes(rows,method,eta)
        ranks.append(s)
    rank=np.concatenate(ranks)
    assert np.isfinite(rank).all()
    return P[np.argsort(rank,kind='stable')]
def shortlist(P,groups,i):
    # Assumes both focal powers retain their original signs. Ranking affects
    # membership, not the order seen by the published kmeans implementation.
    if P is None:return groups
    out=[]
    for j,rows in enumerate(groups):
        n=max(2,len(rows)//2)
        _,a=np.unique(P[:,j],return_index=True)
        q={i[j]}
        for k in np.sort(a):
            q.add(P[k,j])
            if len(q)==n:break
        order=np.asarray([k for k in rows if k in q],np.int32)
        assert i[j]in order and len(order)==n
        out.append(order)
    return out

def structural(t,P,which='gc',starting=None):
    """All d-line matched and valid inverse seeds for a proposed block.
    Match a fraction of the total target chromatic transfer. The two unknown
    thickness coordinates determine all four curvatures and the gap for fixed
    isolated powers and d-line ABCD. Roots must pass the unreduced equations.
    """
    L=G[P]
    if starting is None:
        K=tuple(np.full(len(P),s)for s in t['frame'])
        X=np.full(len(P),t['X']);Y=np.full(len(P),t['Y'])
        Z=np.full(len(P),t['Z'])
    else:
        K,X,Y,M,_=existing(starting,L)
        Z=M[0]+t['Z']-t['M'][0]
    f=t['f']
    zd,fc,A,c4=physical(K,X,Y,L,f)
    batches=[[(1 if starting is None else 5,zd[j].copy())]for j in range(len(P))]
    stats=Counter(dline_proposed=len(zd))
    if which=='dline':return batches,stats
    here=np.array(color(K,X,Y,L,Z))
    T=np.atleast_2d(t['goal']).T
    alpha=np.array([.25,.65,1.])
    tau=np.repeat(alpha,len(P))[None,:]
    idx=np.tile(np.arange(len(P)),len(alpha))
    J=tuple(k[idx] for k in K)
    diff=here[:,idx]*(1.-tau)+tau*T
    w=np.array([1.,0.,-1.])
    spectra=L[idx]
    eq=polys(J,spectra,Z[idx],diff,w)
    q,j,U,W=roots5(eq,-3.,4.)
    stats.update(quintics=len(idx),roots=len(q))
    if not len(q):return batches,stats
    kr=tuple(k[q] for k in J);p=idx[q]
    with np.errstate(all='ignore'):
        z,fc,A,c4=physical(kr,U,W,L[p],f)
        d0=np.array(color(kr,U,W,L[p],Z[p]))
        error=np.max(np.abs(d0-diff[:,q]),axis=0)
        good=(error<1.e-8)&np.isfinite(error)&np.isfinite(fc)&np.isfinite(c4)&np.isfinite(z).all(1)
        stats.update(real_roots_verified=int(sum(good)))
        good&=(z[:,0]>=0.)&(z[:,0]<15.)&(abs(z[:,1])<22.)&(abs(z[:,2])<22.)&(abs(c4)<22.)
        good&=np.all(z[:,[3,5]]>=.2,axis=1)&(z[:,4]>=0.)&np.all(z[:,3:6]<=90.,axis=1)
        stats.update(root_seeds=int(sum(good)),root_pairs=len(np.unique(p[good])))
    for r in np.flatnonzero(good):
        code=(2 if starting is None else 6)+q[r]//len(P)
        batches[p[r]].append((int(code),z[r].copy()))
    return batches,stats
def test(keys=('r3fit90172','r3fit90103','d5_bestApex')):
    from base import unique
    from d5gc_target import KEYS
    for k in keys:
        t=workspace(k);t['key']=k
        t,count=add_gc(t)
        p=pools(unique,t['i'],12454,64)
        I=candidates(t,p,143,'buch')
        val=np.flatnonzero(np.all(I==t['i'][None],axis=1))
        assert len(val)==1 and len(I)==4096
        rec,stat=structural(t,I)
        assert np.max(abs(t['x'][:6]-rec[val[0]][0][1][:6]))<1.e-9
        assert stat['root_seeds']>0
        print(k,int(val[0])+1,stat,count)
if __name__=='__main__':test()
