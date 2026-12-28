"""Continuation in a field-by-spectrum orthonormal basis, with an optional NA path."""
from r2_extended import extend
extend()
from gpu import cp,mod,grids,merit,optimize
from base import G,N,grid,names,measure,NC
from duty import pace
from endpoint_seeds import memory
from pathlib import Path
import numpy as np
import json,sys,time

source=Path('model.cpp').read_text()
# Two scalar search controls in a private copy of our own tracer. Both are
# exactly one on the final stage. The unchanged tracer does the final check.
for before,after in [('double *info,double eps)','double *info,double eps,double pupilScale,double fieldScale)'),
        ('stop=fabs(a)*6.25;', 'stop=fabs(a)*6.25*pupilScale;'),
        ('ang=fi*.0261799387799149437,','ang=fi*.0261799387799149437*fieldScale,')]:
    assert source.count(before)==1
    source=source.replace(before,after)
engine=cp.RawModule(code=source+Path('r2_tensor_kernel.cu').read_text(),options=('--std=c++17',))


def project(z,g,s,k,path,eps,grad=False):
    p,it=grid(k)
    n=len(p);B=len(z);rep=10 if grad else 1
    assert z.flags.c_contiguous and path.flags.c_contiguous and g.flags.c_contiguous
    assert g.dtype==z.dtype==path.dtype==cp.float64 and s.dtype==cp.int32
    t=cp.empty((B,rep,n*18+NC))
    engine.get_function('spectralField')(((B*rep+63)//64,),(64,),
        (z,g,s,cp.asarray(p),path,np.int32(B),np.int32(n),np.int32(it),np.int32(rep),t,np.float64(eps)))
    if grad:t[:,1:]=(t[:,1:]-t[:,0:1])*1.e6
    return t


def family(n,seed,mode):
    random=np.random.default_rng(seed)
    branch=random.permutation(np.arange(n)%8)
    spec=np.array([[.33,1.7,1.1],[1.45,.35,.5],[.57,.63,2.],
       [.8,2.,.27],[1.,1.,1.],[1.,1.,1.],[.43,1.48,.74],[2.,.5,.24]])
    field=np.array([[1.8,.33,.55],[.35,1.7,.96],[.55,.68,1.7],
        [1.35,.73,.24],[.36,2.,.48],[1.4,.48,1.42],[1.7,.84,.46],[.4,.73,1.96]])
    schedule=np.array([[.65,.62],[.76,.94],[1.05,.65],[.84,1.24],[1.24,.78],
        [1.22,1.19],[.48,.54],[1.12,1.38]])
    w=field[branch,:,None]*spec[branch,None,:]
    w*=np.exp(random.normal(0.,.24,w.shape))
    w/=np.sqrt(np.mean(w*w,axis=(1,2),keepdims=True))
    radius=schedule[branch]*np.exp(random.normal(0.,.025,(n,2)))
    if mode in ('fixed','pupil'):w.fill(1.)
    if mode in ('fixed','modes'):radius.fill(1.)
    assert mode in ('fixed','modes','pupil','joint')
    return np.ascontiguousarray(np.column_stack((w.reshape(n,9),radius))),branch


def parity(z,i,s):
    ids=slice(0,16);eps=.00005
    z=cp.ascontiguousarray(cp.asarray(z[ids]));g=cp.ascontiguousarray(cp.asarray(G[i[ids]]))
    s=cp.asarray(s[ids],dtype=cp.int32)
    p=cp.ones((len(s),11))
    Q=np.array([[1.,1.,1.],[1.,0.,-1.],[1.,-2.,1.]])
    Q/=np.linalg.norm(Q,axis=1)[:,None]
    for k in (12,2):
        a=grids(z,g,s,k,eps,False)[:,0].get()
        b=project(z,g,s,k,p,eps)[:,0].get()
        valid=np.max(abs(a[:,:-NC]),axis=1)<.5
        assert valid.sum()>2
        raw=a[valid,:-NC].reshape(-1,3,3,a[:,:-NC].shape[1]//9)
        check=np.einsum('ki,lj,bijp->bklp',Q,Q,raw).reshape(len(raw),-1)
        error=np.max(abs(check-b[valid,:-NC]))
        value=np.max(abs(np.linalg.norm(a[valid,:-NC],axis=1)-np.linalg.norm(b[valid,:-NC],axis=1)))
        pen=np.max(abs(a[valid,-NC:]-b[valid,-NC:]))
        print('identity',k,'n',valid.sum(),'rays',error,'merit',value,'constraint',pen)
        assert max(value,error,pen)<2.e-11


def step(z,g,s,k,mu,iterations,path,eps,lam_init):
    B=len(z)
    eye=cp.diag(cp.array([1.,1.,1.,.35,1.,.35,1.,2.,.025]))
    lam=cp.full(B,lam_init)
    for _ in range(iterations):
        pace(cp)
        out=project(z,g,s,k,path,eps,True)
        y=out[:,0];J=out[:,1:,:-NC];T=out[:,1:,-NC:]
        mat=J@J.transpose(0,2,1)+lam[:,None,None]*eye
        rhs=cp.concatenate((-J@y[:,:-NC,None],T),axis=2)
        sol=cp.linalg.solve(mat,rhs)
        A=T.transpose(0,2,1)@sol
        b=cp.ascontiguousarray(y[:,-NC:]+A[:,:,0])
        M=cp.ascontiguousarray(A[:,:,1:])
        alpha=cp.empty_like(b)
        mod.get_function('dual')((B,),(32,),(M,b,alpha,np.int32(9),np.float64(1./mu**2),np.int32(NC)))
        candidate=z+sol[:,:,0]-(sol[:,:,1:]@alpha[:,:,None])[:,:,0]
        q=project(candidate,g,s,k,path,eps,False)[:,0]
        accepted=merit(q,mu)<merit(y,mu)
        z=cp.where(accepted[:,None],candidate,z)
        lam=cp.clip(lam*cp.where(accepted,.36,6.),1.e-14,.01)
    return z


def execute(src,dst,mode,count=None):
    q=np.load("models/"+src+".npz")
    Z,I,S=[q[k][:count]for k in ('z','i','s')]
    print("GPU",cp.cuda.runtime.getDeviceProperties(0)['name'],"starts",len(Z),"mode",mode)
    parity(Z,I,S)
    X,branch=family(len(Z),663973,mode)
    stages=[(12,.076,17,1.),(8,.23,17,.55),(1,.65,18,.16),(2,2.45,20,0.)]
    rows=[]
    t=time.monotonic()
    eps=.00005
    for a in range(0,len(Z),1024):
        sl=slice(a,a+1024)
        z=cp.ascontiguousarray(cp.asarray(Z[sl]))
        s=cp.asarray(S[sl],dtype=cp.int32)
        g=cp.ascontiguousarray(cp.asarray(G[I[sl]]))
        path=cp.asarray(X[sl])
        unweighted=[]
        for k,mu,n,beta in stages:
            control=cp.exp(beta*cp.log(path))if beta else cp.ones_like(path)
            z=step(z,g,s,k,mu,n,control,eps,1.e-6)
            # Full EPD and field, ordinary local tracer at every checkpoint.
            c=cp.sqrt(merit(grids(z,g,s,2,eps)[:,0],2.45))*1.e3
            unweighted.append(c.get())
        rows.append((z.get(),np.stack(unweighted,axis=1)))
        if a%3072==0:
            print('stage',a,'quantile',np.quantile(unweighted[-1],[0,.01,.5]),'seconds',round(time.monotonic()-t,2))
            memory('tensor')
    x,state=map(np.concatenate,zip(*rows))
    c=state[:,-1]
    np.savez("models/"+dst+".npz",z=x,i=I,s=S,c=c,checkpoints=state,path=X,branch=branch,stages=np.array(stages))
    j=np.argmin(c);r,v,a=measure(x[j],I[j],S[j],5,eps)
    print(mode,'best',c[j],'dense',r,'residual',v,*[names[k]for k in I[j]])
    print('total',len(c),'stages',stages,'seconds',time.monotonic()-t)


if __name__=="__main__":execute(*sys.argv[1:4],*map(int,sys.argv[4:]))
