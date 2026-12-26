"""Adaptive dual lower bounds on a damped two-block material exchange.

Only the 19-dimensional whitening, the per-side reduced arrays and final
ordering are host linear algebra. All Cartesian candidate prices are CUDA.
"""
import numpy as np
from base_dg import ROOT,require
from gpu_runtime import digest
import pairing

STEPS=7
SUBSET=8192

def whiten(J,mu,rho,C,elastic,price,L,R,gL,gR):
    """Return normalized halfspaces, separate sides and an initial dual ray."""
    d=J.shape[1]
    require(J.ndim==C.ndim==2 and C.shape[1]==d and mu>0 and rho>0,'damped linearization')
    # H = T^T T with a stable square root, even if J is nearly singular.
    T=np.linalg.qr(np.vstack([J,mu*np.eye(d)]),mode='r')
    A=np.linalg.solve(T.T,C.T).T
    B=np.column_stack((A,elastic/rho))
    norm=np.linalg.norm(B,axis=1)
    require(np.all(norm>0.) and np.all(price>=0.) and d+1<=32,'nonzero inequality normals')
    unit=B/norm[:,None]
    def side(P,g):
        rhs=(np.linalg.solve(T.T,J.T@P.T).T@A.T-g)/norm[None,:]
        return rhs,rhs@(norm*price)
    eta,u=side(L,gL)
    theta,v=side(R,gR)
    init=price@B
    arrays=(unit.T,eta,theta,u,v,init)
    require(all(np.isfinite(z).all() for z in arrays),'finite dual coordinates')
    return arrays

def device(acc,parts,index,baseline,steps=STEPS,refine=True):
    import cupy as cp
    src=ROOT/'gpu_cone.cu'
    if 'cone_bound' not in acc.cache:
        mod=cp.RawModule(code=src.read_text(),options=('--std=c++17','--prec-div=true','--prec-sqrt=true'))
        acc.cache['cone_bound']=mod.get_function('cone_bound')
    V,L,R,p,q,init=parts
    m,n=len(L),len(R)
    dim,rows=V.shape
    k=len(index)
    require(k>0 and 1<=dim<=32 and 0<rows and L.shape==(m,rows) and R.shape==(n,rows) and
            p.shape==(m,) and q.shape==(n,) and init.shape==(dim,) and 1<=steps<=64 and
            np.shape(baseline)==(k,) and index.shape==(k,) and 0<=index.min()<=index.max()<m*n<2**31 and
            index.dtype.kind in 'iu','cone kernel shape')
    event=acc.mark('cone_passes',k*(steps+1))
    args=[cp.asarray(a,dtype=cp.float64,order='C') for a in parts]
    sub=cp.asarray(index,dtype=cp.int32,order='C')
    val=cp.asarray(baseline,dtype=cp.float64,order='C')
    out=cp.empty((k,steps+1),dtype=cp.float64)
    acc.run('cone_bound',k*32,*args,sub,val,k,n,rows,dim,steps,int(refine),out)
    acc.end(event,[*args,val,out])
    a=out.get()
    require(np.isfinite(a).all() and np.all(a[:,0]>=baseline) and np.all(np.diff(a,axis=1)>=0.),'dual monotonicity')
    return a

def shortlist(P,a,b,limit,pa,pb,refine=True):
    m,n=len(a.ids),len(b.ids)
    # Charge a complete Cartesian screen upstream. Further rounds count
    # as separate algebra evaluations even though only one kernel is run.
    available=P.meter.available()[0]
    k=min(m*n,SUBSET,max(limit,(available-120000)//(STEPS+1)))
    A,B,_,_=pairing.profile(a.residual,b.residual,P.J,P.mu)
    base,I,J,report=P.L.nearest(A,B,k,pa,pb)
    mask=I*n+J
    parts=whiten(P.J,P.mu,P.rho,P.C,P.slack,P.origin['y'],a.residual,b.residual,a.slack,b.slack)
    P.meter.algebra('cone_passes',k*(STEPS+1))
    v=device(P.L.accel,parts,mask,base,refine=refine)
    h=v[:,-1]
    order=np.lexsort((mask,h))[:limit]
    require(len(order)==min(limit,k),'dual shortlist')
    tail=float(min(h[order[-1]],base[-1] if k<m*n else np.inf))
    report.update(adaptive=dict(count=k,charges=k*(STEPS+1),iterations=STEPS,reoptimize=refine,
        left_out=m*n-k,outside_bound=float(base[-1]) if k<m*n else None,
        lower_frontier=tail,mean_increment=np.mean(v-base[:,None],axis=0),
        new_indices=np.count_nonzero(order>=limit),sha256=digest(ROOT/'gpu_cone.cu')))
    return h[order],I[order],J[order],report

