"""Least-squares compensation and exact top-k for an additive two-side model.
This certifies the finite surrogate ordering only. Verify optics afterwards.
"""
import numpy as np
from scipy.spatial import cKDTree
from base_dg import require

def profile(A,B,J,mu,price=None,constraints=None,left=None,right=None):
    """Residual A_i+B_j+Jx. A common nonnegative dual supports constraints
    Cx+left_i+right_j >= 0. The prox penalty is mu**2 * ||x||**2.
    """
    require(mu>0.,'damping')
    U,s,V=np.linalg.svd(J,full_matrices=False)
    def drop(a):return a-((a@U)*(1.-mu/np.hypot(mu,s)))@U.T
    if price is None:return drop(A),drop(B),np.zeros(len(A)),np.zeros(len(B))
    price=np.asarray(price)
    require(np.all(price>=0.),'negative dual price')
    u=constraints.T@price
    Q,R=np.linalg.qr(np.vstack([J,mu*np.eye(J.shape[1])]),mode='reduced')
    shift=np.linalg.solve(R,np.linalg.solve(R.T,u))
    h=2.*(J@shift)
    return drop(A),drop(B),A@h-2.*(left@price)-u@shift,B@h-2.*(right@price)

def embedding(A,B,pa,pb,rank):
    """Two-sided prices become distances to zero on orthogonal axes.
    Translation is shared by A and -B. Use the norm of the orthogonal remainder.
    """
    a0,b0=float(np.min(pa)),float(np.min(pb))
    m=len(A);p=np.vstack((A,-B))
    p-=np.mean(p,axis=0)
    if rank and rank<min(p.shape):
        idx=np.linspace(0,len(p)-1,min(len(p),2*rank+5),dtype=int)
        _,_,Q=np.linalg.svd(p[idx],full_matrices=False)
        q=Q[:rank];Y=p@q.T
        z=np.linalg.norm(p-Y@q,axis=1)
        p=np.column_stack((Y,z))
    a=np.column_stack((p[:m],np.sqrt(pa-a0),np.zeros(m)))
    b=np.column_stack((p[m:],np.zeros(len(B)),np.sqrt(pb-b0)))
    return a,b,a0+b0

def _order(v,x,y,k):
    idx=np.lexsort((y,x,v))[:k]
    return v[idx],x[idx],y[idx]

def nearest(A,B,k=8,pa=None,pb=None,rank=12,block=128):
    """Globally smallest k pairs. Projected search determines an upper radius.
    Test every compressed point within it with the original vectors and prices.
    """
    A=np.asarray(A,float);B=np.asarray(B,float)
    m,n=len(A),len(B)
    if pa is None:pa=np.zeros(m)
    if pb is None:pb=np.zeros(n)
    require(A.ndim==B.ndim==2 and A.shape[1]==B.shape[1] and min(m,n,k,block)>0,'rows and k')
    k=min(m*n,int(k))
    a,b,c=embedding(A,B,pa,pb,rank)
    tree=cKDTree(b)
    # A true upper bound from k distinct pairs. More than k rows may be queried.
    take=min(n,(k+m-1)//m+1)
    d,ind=tree.query(a,k=take,workers=1)
    start=np.argsort(d,axis=None,kind='stable')[:k]
    i=start//take;j=ind.reshape(-1)[start]
    def exact(x,y):
        s=A[x]+B[y]
        return np.einsum('ij,ij->i',s,s)+pa[x]+pb[y]
    vmax=float(np.max(exact(i,j)))
    # Absolute safety margin also covers cancellation of signed prices.
    norm=max(1.,np.max(np.abs(pa)),np.max(np.abs(pb)),np.max(np.sum(A*A,axis=1)),np.max(np.sum(B*B,axis=1)))
    pad=256.*np.finfo(float).eps*norm*max(A.shape[1],4)
    vmax=max(0.,vmax-c)+pad
    best=np.empty(0);x=np.empty(0,int);y=x.copy();checked=0
    # Limit both tree candidate storage and high-dimensional gathers.
    size=max(1,min(block,500000//n))
    chunk=max(16,1000000//A.shape[1])
    for left in range(0,m,size):
        rr=tree.query_ball_point(a[left:left+size],np.sqrt(vmax),workers=1,return_sorted=True)
        xx=np.repeat(np.arange(len(rr))+left,np.fromiter(map(len,rr),dtype=int))
        if not len(xx):continue
        yy=np.concatenate([v for v in rr if len(v)]).astype(int)
        checked+=len(xx)
        for s in range(0,len(xx),chunk):
            t=xx[s:s+chunk];u=yy[s:s+chunk]
            best,x,y=_order(np.r_[best,exact(t,u)],np.r_[x,t],np.r_[y,u],k)
        if len(best)==k:vmax=min(vmax,max(0.,best[-1]-c)+pad)
    require(len(best)==k,'incomplete radius search')
    return best,x,y,dict(full=m*n,seed=k,rechecked=checked,reduced_dim=a.shape[1],original_dim=A.shape[1],
          rank=rank,round_guard=pad)

