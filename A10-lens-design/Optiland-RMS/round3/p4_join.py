"""Condition on the first two changes, minimize over a third or a third
and fourth jointly. For positive definite trailing block B=LL', the
conditional cost difference is const + ||d_B L - t||²/2. The nearest
neighbour minimizes the *fixed contact model* for this leading pair.
Re-evaluate with branch switches and nonlinear rays. No global score bound.
"""
from p4_pool import *
from scipy.spatial import cKDTree
from scipy.linalg import solve_triangular
from p4_bvh import Compact
import os
import json,gc
def coords(ij):
    return (np.array(ij)[:,None]*3+np.arange(3)).ravel()
def blocks(seq,r,whole=2):
    left=[];right=[]
    for a in itertools.combinations(seq,whole):
        b=tuple(sorted(set(seq)-set(a)))
        i=coords(a);j=coords(b)
        h=r[np.ix_(j,j)]
        ev=np.linalg.eigvalsh(h)
        if ev.min()<=0:continue
        s=r[np.ix_(i,i)]-r[np.ix_(i,j)]@np.linalg.solve(h,r[np.ix_(j,i)])
        v=np.linalg.eigvalsh(s)
        # Prefer a stable solve. The least negative loose bound helps pruning.
        key=np.log(ev.max()/ev.min())+np.log1p(max(0.,-v.min())*1.e5)
        left.append((key,a,b))
    assert left
    return min(left)[1:]

def rightside(b,r,dc,dim):
    ib=coords(b)
    B=r[np.ix_(ib,ib)]
    L=np.linalg.cholesky(B)
    if len(b)==1:
        u=dc[b[0]]
    else:
        u=np.c_[np.repeat(dc[b[0]],dim,axis=0),np.tile(dc[b[1]],(dim,1))]
    points=u@L
    center=points.mean(0)
    points-=center
    rot=np.linalg.eigh(points.T@points)[1][:,::-1].copy()
    points=points@rot
    if len(b)==2 and os.getenv('P4_COMPACT','1')=='1':
        tree=Compact(points)
    else:
        tree=cKDTree(points,leafsize=25,compact_nodes=True,balanced_tree=True)
    return tree,center,rot,L
def guess(A,B,info,dc,r,g,dim,threshold,chunk=75,width=380,small=False):
    tree,center,rot,L=info
    ia,ib=coords(A),coords(B)
    ra=r[np.ix_(ia,ia)]
    P=-solve_triangular(L,r[np.ix_(ib,ia)],lower=True).T@rot
    off=(-solve_triangular(L,g[ib],lower=True)-center)@rot
    center1=center@rot
    hits=[];estimate=[];nsearch=0;neg=0;fmin=np.inf
    for k in range(0,dim,chunk):
        m=min(dim,k+chunk)-k
        x=np.c_[np.repeat(dc[A[0],k:k+m],dim,axis=0),np.tile(dc[A[1]],(m,1))]
        t=x@P+off
        f0=x@g[ia]+.5*np.einsum('ij,ij->i',x,x@ra)
        w=t+center1
        lb=f0-.5*np.einsum('ij,ij->i',w,w)
        bdist=t-np.minimum(np.maximum(t,tree.mins),tree.maxes)
        may=lb+.5*np.einsum('ij,ij->i',bdist,bdist)
        mask=np.arange(len(x)) if small else np.flatnonzero(may<=threshold+1.e-10)
        if not len(mask):continue
        nsearch+=len(mask)
        if isinstance(tree,Compact):
            cut=np.full(len(mask),np.inf) if small else 2.*(threshold+1.e-10-lb[mask])
            d2,ind=tree.upper(t[mask],cut)
            keep=ind>=0
            if not keep.any():continue
            mask,ind,d2=mask[keep],ind[keep],d2[keep]
            value=lb[mask]+.5*d2
        else:
            dist,ind=tree.query(t[mask],k=1,eps=0.,workers=1)
            value=lb[mask]+.5*dist**2
        neg+=int((value<0.).sum())
        fmin=min(fmin,value.min())
        pick=np.arange(len(mask)) if len(mask)<=width else np.argpartition(value,width-1)[:width]
        hits.append(np.stack([k+mask[pick]//dim,mask[pick]%dim,ind[pick]],axis=1))
        estimate.append(value[pick])
    if not hits:return None
    V=np.hstack(estimate);s=np.argsort(V)[:width]
    K=np.vstack(hits)[s]
    if len(B)==2:K=np.c_[K[:,:2],K[:,2]//dim,K[:,2]%dim]
    return K,V[s],nsearch,neg


def naive(b,r,g,dc,dim):
    out=[]
    ui=coords(b)
    X=np.array([dc[k,:dim,:] for k in b])
    a=np.indices([dim]*len(b)).reshape(len(b),-1).T
    y=X[np.arange(len(b)),a].reshape(len(a),-1)
    return (y@g[ui]+.5*np.einsum('ij,ij->i',y@r[np.ix_(ui,ui)],y)).min()

def run(source,out,n='3',regularizers='0,0.000003',dim='1500',width='430',limit='.00012'):
    p=get(source);t0=time.monotonic()
    ids,dc=changes(p);dim=int(dim);width=int(width)
    n=int(n)
    if dim<1500:
        ix=np.random.default_rng(5222).permutation(1500)[:dim];dc=dc[:,ix].copy();ids=ids[:,ix].copy()
    g=p['r'];rows=[];pool=[]
    for l,reg in enumerate(map(float,regularizers.split(','))):
        Z,L,R=fixed(p,reg)
        parts=[blocks(seq,R)for seq in itertools.combinations(range(6),n)]
        prev=None;info=None
        for A,B in sorted(parts,key=lambda a:a[1]):
            if prev!=B:
                info=None;gc.collect()
                info=rightside(B,R,dc,dim)
                prev=B
            v=guess(A,B,info,dc,R,g,dim,float(limit),width=width,small=(n==3 or dim<1500))
            where=''.join(str(j+1) for j in A+B)
            row=dict(slots=where,reg=reg,implicit=dim**n,leading=dim**2,queries=0,neg=0)
            if v is not None:
                K,F,nsearch,neg=v
                ix=np.tile(p['I'],(len(K),1))
                ix[:,A+B]=ids[np.array(A+B),K]
                d=diff(p,ix)
                c=d@g+.5*np.einsum('ij,ij->i',d,d@R)
                err=float(np.max(abs(c-F)))
                assert err<1.e-8,(err,c[0],F[0])
                if dim<=15:
                    v0=naive(A+B,R,g,dc,dim)
                    assert abs(v0-F[0])<1.e-8,(v0,F[0])
                    row['brute_min']=float(v0)
                y=np.max(abs(d@Z.T),axis=1)
                row.update(queries=nsearch,neg=neg,minimum=float(c[0]),fixed_risk=float(y[0]),error=err,
                           min_under_1=float(c[y<1.].min())if np.any(y<1.)else None,best=desc(ix[0]))
                pool.append(ix)
            rows.append(row)
            print(reg,where,row['queries'],row['neg'],row.get('minimum'),row.get('fixed_risk'),round(time.monotonic()-t0,3),flush=True)
            if pool and len(rows)%5==0:
                np.savez('models/'+out+'.npz',I=np.unique(np.vstack(pool),axis=0).astype(np.int32),source=source)
    I=np.unique(np.vstack(pool),axis=0)
    np.savez('models/'+out+'.npz',I=I.astype(np.int32),source=source)
    doc=dict(seed=source,glass_options=dim,changed=n,settings=list(map(float,regularizers.split(','))),width=width,
         threshold=None if n==3 or dim<1500 else float(limit),unique_pool=len(I),
         unique_implicit=len(parts)*dim**n,checks=rows,elapsed=time.monotonic()-t0,
         scope='Each leading pair compares its nearest trailing solution. This is a floating-point minimum of a local fixed-contact quadratic, not a nonlinear certificate. The negative column counts leading pairs with at least one negative predicted move.')
    save('runs/'+out+'.json',doc)
    print('unique',len(I),'seconds',doc['elapsed'],flush=True)
if __name__=='__main__':run(*sys.argv[1:])

