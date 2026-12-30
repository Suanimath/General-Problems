"""Conditional exact lower estimates for the discrete least-squares
proposal. The bound applies to a frozen quadratic only. Each proper
subset keeps three continuous index coordinates per undecided lens.
Any dual shift gives a valid identity and nonnegative prices.
"""
import ctypes as ct, hashlib, itertools, math, subprocess, sys, time
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.linalg import block_diag
from scipy.sparse import csc_matrix
from p4_cone import cb,config
import q4_core as qc
import p4_raw as pr

@lru_cache(None)
def library():
    a=Path('r5_decode.cpp');path=Path('runs/r5_decode.so')
    if not path.exists()or path.stat().st_mtime<a.stat().st_mtime:
        subprocess.run(['g++','-O3','-std=c++17','-march=native','-ffp-contract=off','-shared','-fPIC',str(a),'-o',str(path)],check=True)
    fn=ct.CDLL(str(path)).next_block
    fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*4+[ct.c_int]+[ct.c_void_p]*5
    return fn
def expand(old,vec,X,price,n,per):
    z=np.empty(n);p=np.empty(n,np.int32);j=np.empty(n,np.int32)
    u=np.empty(1);stats=np.empty(2,np.int64)
    a=[np.ascontiguousarray(t,float)for t in (old,vec,X,price)]
    assert vec.shape==(len(old),3)and X.shape==(len(price),3)
    assert np.all(np.diff(price)>=0.)and price[0]==0.
    ptr=lambda v:v.ctypes.data
    m=library()(len(old),len(price),n,*map(ptr,a),per,ptr(z),ptr(p),ptr(j),ptr(u),ptr(stats))
    assert m>0 and np.isfinite(z[:m]).all()
    return z[:m],p[:m],j[:m],float(u[0]),stats
def sum3(A):
    return np.sum(A*A,axis=-1)
def split(H,amount=.89):
    # H >= D, using each single-element Schur complement and the
    # largest generalized eigenvalue to account for cross terms.
    assert 0<=amount<1
    if amount==0:return H.copy(),np.zeros_like(H)
    P=np.linalg.inv(H)
    B=block_diag(*(np.linalg.inv(P[j:j+3,j:j+3])for j in range(0,len(H),3)))
    B=(B+B.T)*.5
    U=np.linalg.cholesky(B)
    tau=amount/np.linalg.eigvalsh(U.T@P@U)[-1]
    return H-tau*B,tau*B
def shift(U,h,limits=None,steps=42,tol=2.e-11):
    # rows U[i,j] = K^(1/2) x_ij. Min |y|^2-sum t_i under
    # t_i <= h_ij + 2 <U_ij,y>. Any returned y is safe for ranking.
    n,k,d=U.shape;E=np.eye(n);y=np.zeros(d);keep=set()
    best=-np.inf;gap=np.inf
    scale=30.
    if limits is None:limits=np.full(n,k)
    def price(y):return h+2.*(U@y)
    def lower(y):return price(y).min(1).sum()-y@y
    t0=lower(y)
    for it in range(steps):
        T=price(y);m=T.min(1);val=m.sum()-y@y
        if val>best:best=val;Y=y.copy()
        if it and -s.obj_val/scale**2-best<=tol:break
        for a in range(n):
            keep.update((a,i)for i in np.argpartition(T[a],min(2,k-1))[:3])
        a,b=map(np.asarray,zip(*sorted(keep)))
        A=np.c_[-2.*U[a,b]*scale,E[a]];rhs=h[a,b]*scale**2
        P=np.diag(np.r_[np.full(d,2.),np.zeros(n)])
        obj=np.r_[np.zeros(d),-np.ones(n)]
        opt=config()
        s=cb.DefaultSolver(csc_matrix(P),obj,csc_matrix(A),rhs,
                [cb.NonnegativeConeT(len(A))],opt).solve()
        y=np.array(s.x)[:d]/scale
        if not np.isfinite(y).all():break
    val=lower(y)
    if val>best:best=val;Y=y.copy()
    gap=-float(s.obj_val)/scale**2-best if it>=0 else np.inf
    return Y,dict(rounds=it+1,rows=len(keep),lb=float(best),initial=float(t0),gap=gap,status=str(s.status))
def factor(Q,X,amount=.89,use=True):
    K,D=split(Q[:-1,:-1],amount)
    L=np.linalg.cholesky(K);n=len(X)
    U=np.einsum('ijl,ilm->ijm',X,L.reshape(n,3,-1))
    h=2.*np.einsum('ijl,il->ij',X,Q[:-1,-1].reshape(n,3))
    for a in range(n):
        sl=slice(a*3,3*a+3)
        h[a]+=np.sum(X[a]*(X[a]@D[sl,sl]),axis=1)
    if use:y,info=shift(U,h)
    else:
        # Recover ordinary triangular sphere decoding for D=0.
        assert amount==0
        y=np.linalg.solve(L,-Q[:-1,-1]);info=dict(rounds=0)
    p=h+2.*(U@y)
    lb=Q[-1,-1]-y@y+p.min(1).sum()
    return L,y,p-p.min(1,keepdims=True),lb,info

def columns(lenses):
    return (np.array(lenses,int)[:,None]*3+np.arange(3)).ravel()
def decompose(L,order):
    n=len(order)
    # Rotate by an orthogonal matrix. Block r is independent of all
    # lenses not yet assigned by the time step r ends.
    ix=columns(order[::-1]);O=np.linalg.qr(L.T[:,ix])[0]
    T=O[:,columns(np.arange(n)[::-1])]
    B=L@T
    for m,i in enumerate(order):
        assert np.max(abs(B[3*i:3*i+3,:3*m]),initial=0.)<1.e-8
    return T
def choose(L,y,p,X,eps=.0015,allow=()):
    # Evaluate residual dimension after a trial assignment, relaxing
    # the rest as free continuous variables. Cheap at the root.
    n=len(X);order=list(allow);t=np.zeros_like(y)
    while len(order)<n:
        scores=[]
        for i in sorted(set(range(n))-set(order)):
            rem=[j for j in range(n)if j not in order+[i]]
            Z=decompose(L,order+[i]+rem)[:,len(order)*3:len(order)*3+3]
            a=p[i]+sum3((X[i]@L[i*3:i*3+3]+t-y)@Z)
            r=a.min()
            cost=np.sum(np.exp(-np.minimum((a-r)/eps,75.)))
            scores.append((float(cost),i,int(a.argmin())))
        _,i,j=min(scores);order.append(i)
        t+=X[i,j]@L[3*i:3*i+3]
    return order
def evaluate(Q,X,ids):
    d=np.column_stack([X[np.arange(len(X)),ids].reshape(len(ids),-1),np.ones(len(ids))])
    return np.sum((d@Q)*d,1)
def decode(Q,X,cap=4096,top=70,amount=.89,order=None,per=0,eps=.0015,relax=True):
    L,y,p,lb,info=factor(Q,X,amount,relax);n=len(X)
    if order is None:order=choose(L,y,p,X,eps)
    assert sorted(order)==list(range(n))
    T=decompose(L,order);U=L@T;res=(-y@T)[None]
    ids=np.full((1,n),-1,np.int32);energy=np.array([lb])
    stats=[];gap=np.inf;examined=0
    for k,a in enumerate(order):
        ix=np.argsort(p[a],kind='stable')
        A=X[a,ix]@U[3*a:3*a+3]
        sl=slice(3*k,3*k+3)
        size=top if k==n-1 else cap
        energy,u,j,b,t=expand(energy,res[:,sl],A[:,sl],p[a,ix],size,per if per and k<n-1 else len(ix))
        res=res[u]+A[j];ids=ids[u];ids[:,a]=ix[j]
        gap=min(gap,b);examined+=int(t[0])
        stats.append([int(a),len(u),int(t[0]),int(t[1]),float(energy[0]),float(energy[-1]),float(b)if np.isfinite(b)else None])
    check=evaluate(Q,X,ids)
    err=np.max(abs(check-energy))
    assert err<=2.e-8*(1.+abs(check).max())
    info.update(order=list(map(int,order)),trace=stats,examined=examined,bound=float(lb),head=float(energy[0]),
        tail=float(energy[-1]),discard=float(gap)if np.isfinite(gap)else None,
        complete=int(np.sum(energy<=gap+1.e-13)),err=float(err))
    return ids,energy,info
def sample(key='p4rawPost'):
    a=dict(np.load('models/'+key+'.npz'))
    assert np.array_equal(a['glasspoints'],pr.V[qc.catalogue])
    return a
def terms(a,k):
    Q=a['Q'][k];D=a['glasspoints'][None,:,:]-a['v'][k,25:].reshape(6,1,3)
    return Q,D
def test(tag='r5_unit'):
    rng=np.random.default_rng(54954);err=[];gaps=[];checks=[]
    for d,k in ((1,3),(2,6),(3,13),(4,7),(6,4)):
        for v in range(3):
            M=rng.normal(size=(42,d*3+1))*np.geomspace(1.e-4,1.,d*3+1)
            Q=M.T@M;X=rng.normal(size=(d,k,3))
            I=np.array(list(itertools.product(range(k),repeat=d)))
            vals=np.sort(evaluate(Q,X,I))
            m=min(57,len(vals));o=rng.permutation(d).tolist()
            for level in (0.,.37,.97):
                ix,c,out=decode(Q,X,cap=k**(d-1),top=m,order=o,amount=level,relax=level!=0.)
                err.append(float(np.max(abs(c-vals[:m]))))
                assert abs(c-vals[:m]).max()<1.e-8 and out['complete']==m
                assert out['bound']<=vals[0]+1.e-9
                j,c2,s=decode(Q,X,cap=5,top=m,amount=level,relax=level!=0.)
                gaps.append(float(c2[0]-vals[0]));r=s['complete']
                assert np.max(abs(c2[:r]-vals[:r]),initial=0.)<1.e-8
                assert min(c2[0],np.inf if s['discard'] is None else s['discard'])<=vals[0]+1.e-9
    print('fixtures',len(err),max(err),'limited',max(gaps),flush=True)
    a=sample();t=time.monotonic()
    for k in (0,1,2,3,16,19,104,107):
        Q,X=terms(a,k)
        for amt in (0.,.92):
            I,e,r=decode(Q,X,cap=2400,top=60,amount=amt,relax=amt!=0.)
            r.update(k=k,split=amt,first=qc.desc(qc.catalogue[I[0]]));checks.append(r)
            print(k,amt,r['order'],r['complete'],r['examined'],round(r['bound'],6),round(e[0]**.5,7),round(time.monotonic()-t,2),flush=True)
    qc.save('runs/'+tag+'.json',dict(seed=54954,fixtures=len(err),exhaustive=max(err),limited=max(gaps),checks=checks))
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
