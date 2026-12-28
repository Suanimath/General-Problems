"""Batched CUDA FP64 replay of locked catalogue choices.

This module shares the analytic optical adjoint with q4_cpu. The dual
of the damped geometry QP is solved approximately. Only independent
doublets/benchmarks and unmodified evaluation archives certify candidates.
"""
from q4_cpu import *
import cupy as cp
from duty import pace
import hashlib,os
from functools import lru_cache

def source():
    a=Path('adjoint.cu').read_text()
    a=a[:a.index('D double sag(')]
    a=a.replace('2e-7','hstep')
    a=a.replace('double efl,double fnum){','double efl,double fnum,double hstep){')
    a=a.replace('W=N*30+46','W=N*30+5')
    s=Path('q4_adj.cpp').read_text()
    s=s[s.index('static inline void mech0'):s.index('static inline int prepare0')]
    s=s.replace('static inline','__device__ __forceinline__')
    return a+s+Path('p4_fast.cu').read_text()
@lru_cache(None)
def lib4():
    return cp.RawModule(code=source(),options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
def call(key,n,*args,block=128):
    args=tuple(np.int32(z) if type(z)==int else np.float64(z) if type(z)==float else z for z in args)
    lib4().get_function(key)(((n+block-1)//block,),(block,),args)
@lru_cache(None)
def constants(key,k):
    cfg=CPU(read('models/'+key+'.json'),k)
    return cp.asarray(cfg.cfg),float(cfg.cfg[0]),float(cfg.cfg[1]),cp.asarray(cfg.nodes),cfg.N,cfg.mode
def raw4(X,k,jac=False,it=4,key='f4c'):
    cfg,efl,fnum,nodes,N,mode=constants(key,k)
    B=len(X)
    assert X.dtype==cp.float64 and X.flags.c_contiguous and X.shape==(B,43)
    R=26 if jac else 1;M=N*30+12;K=M-7
    S=cp.empty((B,R,47));T=cp.empty((B,R,45));bad=cp.zeros(B,cp.int32)
    h=1.e-6
    call('prepare',B*R,X,X,mode,B,43,R,S,T,bad,efl,fnum,h)
    if jac:
        V=cp.empty_like(S)
        call('prepare',B*R,X,X,mode,B,43,R,V,T,bad,efl,fnum,-h)
        call('pchain',B*R*45,S,V,T,B,R,h)

    Y=cp.zeros((B,45 if jac else 1,M));rad=cp.zeros((B,12,15*N))
    call('rays',B*15*N,S,nodes,B,R,N,mode,it,0,Y,rad,bad,bad)
    if jac:
        idx=cp.argmax(rad,axis=2).astype(cp.int32)
        call('rays',B*12,S,nodes,B,R,N,mode,it,1,Y,rad,idx,bad)
        Z=T@Y
    else:
        Z=Y
        Z[:,0,-12:]=cp.max(rad,axis=2)
    result=cp.empty((B,R,K))
    g=cp.empty((B,R,40))
    call('center',B*R*5,Z,result,nodes,B,R,N,bad,1.,efl)
    call('pmech',B*R,S,T,Z,cfg,N,B,R,g,bad)
    return result*1.e3,g,bad

def optimize(X,k,nsteps,weight,l0=.00012,key='f4c',slots=11,cycles=11,aim=4):
    x=cp.ascontiguousarray(cp.asarray(X))
    free=cp.asarray(geoid)
    cols=free+1;B=len(X)
    D=cp.diag(cp.asarray(metric[geoid]**2))
    L=cp.full(B,float(l0));acc=cp.zeros(B,cp.int32)
    def merit(r,s):
        return cp.sum(r*r,1)+weight**2*cp.sum(cp.minimum(s,0.)**2,1)
    for i in range(nsteps):
        pace(cp)
        y,g,bad=raw4(x,k,True,aim,key)
        J=y[:,cols];C=g[:,cols];r=y[:,0];s=g[:,0]
        M=J@J.transpose(0,2,1)+L[:,None,None]*D
        rhs=cp.concatenate([-J@r[:,:,None],C],2)
        V=cp.linalg.solve(M,rhs)
        U=C.transpose(0,2,1)@V
        d=cp.ascontiguousarray(U[:,:,0]+s)
        K=cp.ascontiguousarray(U[:,:,1:])
        mu=cp.empty_like(s)
        call('pdual',32*B,K,d,mu,B,cycles,1./weight**2,block=32)
        step=V[:,:,0]+(V[:,:,1:]@mu[:,:,None])[:,:,0]
        z=x.copy();z[:,free]+=step
        yy,gg,flag=raw4(z,k,False,aim,key)

        before=merit(r,s);after=merit(yy[:,0],gg[:,0])
        accept=(after<before)&(flag==0)&(bad==0)
        acc+=accept
        x=cp.where(accept[:,None],z,x)
        L=cp.clip(L*cp.where(accept,.41,6.),1.e-10,2.e7)
    rr,ss,flags=raw4(x,k,False,aim,key)
    z=cp.sqrt(merit(rr[:,0],ss[:,0]))
    result=cp.stack((z,cp.linalg.norm(rr[:,0],axis=1),cp.min(ss[:,0],axis=1),acc,L,flags),1)
    return x.get(),result.get()

def verify(tag='p4Fast',src='p4gLeft'):
    t=time.monotonic()
    y=np.load('models/'+src+'.npz')
    anchors=np.vstack([baseline('f4n1')[0],baseline('f4c')[0]])
    X=np.ascontiguousarray(np.vstack([anchors,y['x'][:125]]))
    report=[];k=7
    cpu=CPU(read('models/f4c.json'),k)
    pace(cp);Y,g,flag=[p.get()for p in raw4(cp.asarray(X),k,True,5)]
    nbad=0;errs=[]
    for j,x in enumerate(X):
        f=cpu(x,26,5)
        if f is None:
            assert flag[j]
            nbad+=1;continue
        assert not flag[j]
        a,b=f
        err=[np.max(abs(Y[j,0]-a[0])),np.max(abs(g[j,0]-b[0])),
           np.linalg.norm(Y[j,1:]-a[1:])/max(np.linalg.norm(a[1:]),1.e-15),np.max(abs(g[j,1:]-b[1:]))]
        errs.append(err)
    print('max err',np.max(errs,axis=0),'n',len(errs),nbad,flush=True)
    assert max(np.max(errs,axis=0)[:2])<1.e-8 and max(np.max(errs,axis=0)[2:])<1.e-4
    begin=time.monotonic()
    for k,weight,it in [(5,1.,30),(7,6.,30),(7,30.,22)]:
        X,Z=optimize(X,k,it,weight)
        print('step',k,float(time.monotonic()-begin),Z[0],np.quantile(Z[:,0],[0,.5,.90]),flush=True)

        diff=[]
        oracle=CPU(read('models/f4c.json'),k)
        for j in np.flatnonzero(Z[:,5]==0):
            y,b=oracle(X[j],1,4)
            p=np.sqrt(y[0]@y[0]+weight**2*np.sum(np.minimum(b[0],0.)**2))
            diff.append(abs(Z[j,0]-p)/max(p,.1))
        assert max(diff)<1.e-6
        report.append(dict(k=k,weight=weight,steps=it,max_rel=max(diff),best=Z[:,0].min(),median=np.median(Z[:,0])))
    info=dict(kernel=hashlib.sha256(source().encode()).hexdigest(),device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
       raw_max=np.max(errs,axis=0).tolist(),accepted=len(errs),refused=nbad,fits=report,elapsed=time.monotonic()-t)
    save('runs/'+tag+'_agreement.json',info)
if __name__=='__main__' and sys.argv[1]=='verify':verify(*sys.argv[2:])

