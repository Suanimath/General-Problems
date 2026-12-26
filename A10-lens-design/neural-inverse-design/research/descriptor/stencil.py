"""Rank-optimal extra rays for a centered equivariant polynomial transfer.
Pupil P and field tangent T are normalized by their specification limits.
The guarantee is for the normalized paraxial limit, not critical ray branches.
"""
from section_fit import *
from math import comb

def nullity(k,s=2):
    d=k-s
    small=comb(d+3,3) if d>=0 else 0
    return 2*small-max(0,d+1),small

def features(u,v,w,d):
    def cheb(x):
        out=[np.ones_like(x),x]
        for i in range(2,d+1):out.append(2.*x*out[-1]-out[-2])
        return out
    a,b,c=cheb(2*u-1),cheb(v),cheb(2*w-1)
    return np.stack([a[i]*b[j]*c[l]for i,j,l in powers(d)],axis=-1)
def geometry(points):
    x,y,h=points.T
    return np.column_stack([x,y,np.zeros_like(h),h])

@lru_cache(16)
def nodes(k,prior=True):
    d=k-(2 if prior else 0)
    if d<0:return np.empty((0,3))
    j=max(8,k+5)
    r=np.sin(np.linspace(0.,.5*np.pi,j))[1:]
    x,a,t=np.meshgrid(r,np.linspace(.02,np.pi-.02,3*j),r,indexing='ij')
    x,a,t=x.ravel(),a.ravel(),t.ravel()
    points=np.column_stack([x*np.sin(a),x*np.cos(a),t])
    u=x*x;v=x*t*np.cos(a);w=t*t
    Z=features(u,v,w,d)
    smallest=np.sqrt(np.maximum(0.,.5*(u+w-np.hypot(u-w,2.*v))))
    q=smallest
    if prior:
        q=q*(w-1.)*(w-mid()**2)
    # A single non-collinear probe identifies two scalar values. Select
    # probes, not scalar rows of the vector-valued fitting matrix.
    scaled=Z*q[:,None]
    idx=qr(scaled.T,pivoting=True,mode='r')[1][:Z.shape[1]]
    require(len(idx)==comb(d+3,3) and np.linalg.matrix_rank(scaled[idx])==len(idx),'singular stencil')
    return points[idx].copy()

def mid():return float(np.tan(np.deg2rad(9.8))/np.tan(np.deg2rad(FOV)))

def structure(U,k):
    y=basis(U,k);q=y.reshape(-1,y.shape[-1])
    s=np.linalg.svd(q,compute_uv=False)
    rank=np.sum(s>s[0]*1.e-11)
    return dict(probes=len(U),columns=q.shape[1],rank=int(rank),null=int(q.shape[1]-rank),
                condition=float(s[0]/s[rank-1]))
def check_rule(k,X):
    old=structure(X,k);predicted,m=nullity(k)
    supplement=geometry(nodes(k,True))
    solo=geometry(nodes(k,False))
    expanded=structure(np.concatenate([X,supplement]),k)
    alone=structure(solo,k)
    missing=structure(np.concatenate([X,supplement[:-1]]),k) if m else old
    require(old['null']==predicted and len(supplement)==m,'predicted gap')
    require(expanded['null']==alone['null']==0 and (not m or missing['null']>0),'minimum')
    return dict(k=k,degree=2*k+1,old=old,predicted_null=predicted,min_extra=m,with_one_less=missing,
                all=expanded,solo=alone,extra=nodes(k,True),minimal=nodes(k,False))
if __name__=='__main__':
    from base_dg import Guard,DATA,save
    from kernel import lattice
    xy=lattice()/15.
    P=np.vstack([np.column_stack([xy,np.zeros(len(xy)),np.full(len(xy),h)])
                      for h in (0.,mid(),1.)])
    root=DATA/'LD01q';guard=Guard(root)
    out=[]
    for k in range(1,7):
        row=check_rule(k,P)
        print(k,row['old']['null'],row['min_extra'],row['solo']['probes'],
                     row['all']['condition'],row['solo']['condition'],flush=True)
        out.append(row);guard.tick(k,6)
    save(root/'geometry.json',out)

