"""Measured left/right interactions in a variable-projection material screen.

The additive half model is retained. Fit only the mixed remainder, never
the values of full candidates in the verification or release archives.
All new optical observations pass through the ordinary billed CUDA packet.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import qr
import pairing
from base_dg import require

def interpolation(features,rank=4):
    """No centring across samples. A zero perturbation must map to zero."""
    u,s,_=np.linalg.svd(features,full_matrices=False)
    d=min(rank,np.count_nonzero(s>s[0]*1.e-8)) if len(s) else 0
    if d==0:return np.empty((len(features),0)),np.empty(0,dtype=int)
    u=u[:,:d]
    chosen=qr(u.T,mode='economic',pivoting=True)[2][:d]
    # Truncate amplification off the skeleton, never on its nodes.
    w=np.linalg.solve(u[chosen].T,u.T).T
    w/=np.maximum(1.,np.linalg.norm(w,axis=1,keepdims=True)/2.)
    require(np.max(abs(w[chosen]-np.eye(d)))<1.e-9,'row interpolation')
    return w,chosen

def basis(x,reference,origin):
    from catalog_search import TRANSFORM
    change=x.half-reference
    glass=change[:,9:].reshape(-1,3,3).transpose(0,2,1)@TRANSFORM.T
    geom=change[:,:9]/np.r_[np.ones(5),np.full(4,5.)]
    def scale(a):
        a=a.reshape(len(change),-1)
        w=np.linalg.norm(a,axis=1)
        m=max(float(np.median(w)),1.e-10)
        return a/np.maximum(m,w[:,None]/3.)
    return interpolation(np.column_stack([scale(glass),scale(geom),scale(x.residual-.5*origin)]))

def product(X,Y,i,j):
    return (X[i,:,None]*Y[j,None,:]).reshape(-1)

def extras(m,n,nodes):
    # Other paired probes, first 8 for shrinkage, last 8 only for diagnosis.
    # Never relabel failed calibration probes as diagnostics, or vice versa.
    result=[]
    for k in range(32):
        p=((2*((7*k+3)%32)+1)*m//64,(2*((13*k+7)%32)+1)*n//64)
        if p in nodes or p in result:continue
        result.append(p)
        if len(result)==16:break
    return result

def shrink(projected,estimated):
    yy=float(np.vdot(projected,projected))
    xx=float(np.vdot(estimated,estimated))
    xy=float(np.vdot(projected,estimated))
    return float(np.clip(xy/xx,0.,1.)) if xx>1.e-24 else 0.,[yy,xx,xy]

@dataclass
class Interaction:
    X:np.ndarray
    Y:np.ndarray
    R:np.ndarray
    report:dict
    def correction(self,i,j):
        return product(self.X,self.Y,i,j)@self.R

def measured(P,a,b,mode):
    """At most 16 interpolation and 16 disjoint calibration/diagnostic pairs."""
    from half_starts import hm,evaluated
    require(mode in ('mixed','zero'),'mixed model choice')
    require(hasattr(P.packet,'work_many'),'CUDA packets required for measurements')
    X,ix=basis(a,P.a,P.r);Y,iy=basis(b,P.b,P.r)
    nodes=[(int(i),int(j))for i in ix for j in iy]
    if not nodes:return None
    extra=extras(len(X),len(Y),nodes)
    probes=nodes+extra
    P.meter.algebra('mixed_model',len(probes)+1)
    points=hm.join(a.half[[i for i,j in probes]],b.half[[j for i,j in probes]],P.z[18])
    truth={}
    for t,y,h in evaluated(P.packet,points,np.arange(len(points))):
        i,j=probes[t]
        truth[t]=y[:,0]-a.residual[i]-b.residual[j]
    d=len(nodes)
    delta=np.array([truth.get(t,np.zeros_like(P.r))for t in range(d)])
    def sample(lo,hi):
        idx=[t for t in range(d+lo,d+hi) if t in truth]
        if not idx:return np.empty((0,len(P.r))),np.empty((0,len(P.r)))
        target=np.array([truth[t]for t in idx])
        pred=np.array([product(X,Y,*probes[t])for t in idx])@delta
        return pairing.profile(target,pred,P.J,P.mu)[:2]
    train=sample(0,8);test=sample(8,16)
    alpha,fit=shrink(*train)
    if len(train[0])<4:alpha=0.
    used=alpha if mode=='mixed' else 0.
    err=[float(np.sum((test[0]-coef*test[1])**2))for coef in [0.,1.,alpha,used]]
    report=dict(mode=mode,rank=[len(ix),len(iy)],nodes=nodes,extra=extra,
                observed=sorted(map(int,truth)),fit=fit,fit_n=len(train[0]),alpha=alpha,used=used,
                check_n=len(test[0]),check_additive=err[0],check_unscaled=err[1],check_scaled=err[2],check_used=err[3])
    return Interaction(X,Y,used*delta,report)

def arrays(model,A,B,J,mu,y,C,a,b,pa,pb,rho,slack):
    """Decompose the priced quadratic exactly in the interaction coordinates."""
    ac=np.vstack([A,model.R])
    ah=np.vstack([a,np.zeros((len(model.R),a.shape[1]))])
    u,v,left,right=pairing.profile(ac,B,J,mu,y,C,ah,b)
    L,W=u[:len(A)],u[len(A):]
    # pairing.profile subtracts the common dual energy from every left row.
    # It belongs exactly once to a pair, never to its interaction increments.
    Q,R=np.linalg.qr(np.vstack([J,mu*np.eye(J.shape[1])]),mode='reduced')
    tmp=np.linalg.solve(R.T,C.T@y)
    price=left[len(A):]+tmp@tmp
    la=left[:len(A)]+pa-(y@slack/rho)**2
    return tuple(np.ascontiguousarray(x,dtype=np.float64)for x in (
         L,v,la,right+pb,model.X,model.Y,2.*L@W.T+price,2.*v@W.T,W@W.T))

def dense_check(parts):
    """Small algebra unit-test reference only. No catalogue search calls this."""
    L,V,pa,pb,X,Y,U,T,H=parts
    z=(X[:,None,:,None]*Y[None,:,None,:]).reshape(len(L),len(V),-1)
    val=np.sum((L[:,None,:]+V[None,:,:])**2,axis=2)+pa[:,None]+pb[None,:]
    return val+np.sum(z*(U[:,None,:]+T[None,:,:]+z@H),axis=2)

def metric(acc,parts):
    """Every pair, including the bilinear correction, is priced on GPU."""
    import cupy as cp
    from base_dg import ROOT
    from gpu_runtime import digest
    src=ROOT/'gpu_cross.cu'
    if 'mixed_metric' not in acc.cache:
        mod=cp.RawModule(code=src.read_text(),options=('--std=c++17','--prec-div=true','--prec-sqrt=true'))
        acc.cache['mixed_metric']=mod.get_function('mixed_metric')
    a,b,pa,pb,X,Y,u,v,H=parts
    m,k=a.shape;n=len(b);r=X.shape[1];s=Y.shape[1];d=r*s
    require(b.shape==(n,k) and X.shape==(m,r) and Y.shape==(n,s) and 1<=d<=16,'mixed coordinates')
    require(pa.shape==(m,)and pb.shape==(n,)and H.shape==(d,d)and u.shape==(m,d)and v.shape==(n,d),'mixed terms')
    mark=acc.mark('mixed_pairs',m*n)
    raw=[cp.asarray(x,dtype=cp.float64,order='C')for x in parts]
    out=cp.empty(m*n,dtype=cp.float64)
    acc.run('mixed_metric',m*n*32,*raw,m,n,k,r,s,out)
    acc.end(mark,[*raw,out])
    val=out.get()
    require(np.isfinite(val).all(),'mixed material metric')
    return val,dict(full=m*n,rechecked=m*n,original_dim=k,rank=[r,s],device='cuda',sha256=digest(src),
                    formula='measured mixed residual with one shared dual vector')

def shortlist(P,model,a,b,limit,pa,pb):
    y=P.origin['y']
    terms=arrays(model,a.residual,b.residual,P.J,P.mu,y,P.C,a.slack,b.slack,pa,pb,P.rho,P.slack)
    val,record=metric(P.L.accel,terms)
    ids=np.argsort(val,kind='stable')[:limit]
    return val[ids],ids//len(b.ids),ids%len(b.ids),record

