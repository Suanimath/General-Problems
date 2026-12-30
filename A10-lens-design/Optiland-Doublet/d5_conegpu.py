"""Batched rational line searches. Real-material Y is always restored
and checked with an independent forward model after proposal generation.
Use GPUQ for the CUDA path. All source compilation is FP64.
"""
from d5_conescan import *
import d5_conescan as base
import d5_sagcoma as sc
import ctypes as ct
@lru_cache(None)
def matrices6():
    table=np.zeros((7,56))
    for n in range(1,7):
        t=.5*(1.-np.cos(np.arange(n+1)*np.pi/n))
        M=np.column_stack([t**j*(1.-t)**(n-j)for j in range(n+1)])
        inv=np.linalg.inv(M)
        table[n,:n+1]=t
        table[n,7:].reshape(7,7)[:n+1,:n+1]=inv
        assert np.max(abs(M@inv-np.eye(n+1)))<1.e-12
    return table
@lru_cache(None)
def section(plan):
    path=[]
    for stage in plan.split(':'):
        for key in (orders[stage]if stage in orders else stage.split('-')):
            lo,hi=bands()[key]['all']
            mask=sum(1<<i for i,j in enumerate('uHTWKA')if j in key)
            assert 0<hi-lo<=6 and lo<=0
            path.append([mask,hi-lo,-lo])
    if not path:return np.zeros((0,3),np.int32)
    return np.array(path,np.int32)
def source():
    return '\n'.join([Path('d5_quartic.h').read_text().split('struct D5Model')[0],Path('d5_bernstein.h').read_text(),
       Path('d5_conestep.h').read_text()])
@lru_cache(None)
def solver6(device):
    src=source()
    if device:
        assert not host
        import cupy as cp
        return cp.RawKernel(src,'cone_steps6',options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
    f=sc.compile5('conebranch',src).cone_steps6
    P=ct.c_void_p
    f.argtypes=[P,P,P,P,ct.c_int,P,ct.c_double,ct.c_double,ct.c_int,P];f.restype=None
    return f
def fast(Y,L,f,goal,nom,plan,device=None,ratio=2.6):
    if device is None:device=not host
    y=Y[:,:6].copy(order='C')
    n=len(Y)
    assert Y.dtype==float and np.ndim(f)==0 and np.shape(nom)==(3,2)
    t=coef.copy();t[4:]/=np.sqrt([2.,6.,2.,6.])
    rec=np.r_[goal,nom[[0,2]].ravel(),t]
    X=np.ascontiguousarray(L,float)
    idx=section(plan);w=matrices6()
    sol=solver6(device)
    if device:
        import cupy as cp
        u,g,d,a,T=map(cp.asarray,[y,X,rec,idx,w]);out=cp.empty((n,4),cp.float64)
        for j in range(0,n,12288):
            count=min(n-j,12288)
            sc.pace(cp)
            sol(((count+63)//64,),(64,),(u[j:],g[j:],d,a,np.int32(len(idx)),T,np.float64(ratio),np.float64(f),np.int32(count),out[j:]))
        y=u.get();info=out.get()
    else:
        info=np.empty((n,4))
        sol(y.ctypes.data,X.ctypes.data,rec.ctypes.data,idx.ctypes.data,len(idx),w.ctypes.data,ratio,f,n,info.ctypes.data)
    return np.column_stack([y,y[:,0]/f]),info
def proposal_cuda(d,L,ids,shape,plan,policy):
    Y=shape6(d,L,ids,shape)
    goal,nom=targets(d,policy);f=d['f']
    sign=np.sign(Y[:,[1,3,5]]);order=np.sign(Y[:,0])
    a=np.all(margins(Y,L,f,sign,order)>=-1.e-10,axis=1)&(np.min(abs(Y[:,:6]),1)>1.e-7)&np.isfinite(Y).all(1)
    k=np.flatnonzero(a)
    t=np.full((len(Y),4),np.nan)
    if len(k):Y[k],t[k]=fast(Y[k],L[k],f,goal,nom,plan)
    assert not np.any(t[:,1]>t[:,0])
    R=recover0(Y,L);slack=np.min(margins(Y,L,f,sign,order),1)
    return R,t[:,0],t[:,1],a&(slack>=-1.e-9),Y,goal,nom
def verify(tag='d5_subsetKnown',n='4800',seed='248164'):
    d=srcdata('d5_bestApex');goal,nom=targets(d,'match')
    rr=np.random.default_rng(int(seed));pool=pairs(1)
    ids=rr.choice(len(pool),int(n),False);I=pool[ids]
    L=G[I];Y=shape6(d,L,ids,'offset9632');f=d['f']
    sign=np.sign(Y[:,[1,3,5]]);order=np.sign(Y[:,0])
    ok=margins(Y,L,f,sign,order).min(1)>=0.
    Y,L,I,sign,order=[v[ok]for v in (Y,L,I,sign,order)]
    initial=np.sum(amplitudes6(Y,L,f,goal,nom)**2,1)
    t0=time.monotonic();axes=[k for k,s in bands().items()if s['degree']<=12]
    out=dict(tag=tag,seed=int(seed),samples=int(n),valid=len(Y),hardware='CPU' if host else 'CUDA',checks=[],
      source=hashlib.sha256(source().encode()).hexdigest())
    for k in axes+['axis','wide:axis','areas','joint','wide:areas']:
        a,v=fast(Y,L,f,goal,nom,k)
        if not host:
            aa,q=fast(Y,L,f,goal,nom,k,False)
            assert np.allclose(aa,a,rtol=1.e-11,atol=1.e-11) and np.allclose(v[:,:2],q[:,:2],rtol=1.e-10,atol=1.e-11)
        r,ref=cone_proposal(d,L,ids[ok],'offset9632',k,'match')[:3:2]
        y=decode(a,L)
        actual=np.sum((fd.forward(y,I)-goal8(goal,nom,f))**2,1)
        err=abs(actual-v[:,1])/(1.+actual)
        e0=abs(initial-v[:,0])/(1.+initial)
        dep=(v[:,1]-ref)/(1.+ref)
        ar=np.quantile(abs(dep),[.5,.99,1.])
        bad=int(sum(dep>1.e-7))
        rec=dict(key=k,disagreement=ar.tolist(),independent=float(err.max()),initial=float(e0.max()),
           lost=bad,better=int(sum(dep< -1.e-7)),roots=int(v[:,2].sum()),feasible=float(margins(a,L,f,sign,order).min()))
        out['checks'].append(rec)
        if bad or k in orders or ':'in k:print(k,rec,flush=True)
        assert np.all(v[:,1]<=v[:,0]) and err.max()<1.e-7 and e0.max()<1.e-7
        assert bad<.002*len(ref) and rec['feasible']>-1.e-8
    out['elapsed']=time.monotonic()-t0
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
    print('complete',len(out['checks']),out['elapsed'],flush=True)
def go(tag='d5_subsetScan',keys='d5_bestApex,mix2',sample='14000',cap='64',seed='19721',
        methods='anchor|axis,anchor|areas,anchor|wide,anchor|wide:axis,anchor|wide:areas,anchor|wide:axis|cal0.2,refract|wide:axis,offset123|wide:axis',
        slot='-1',exclude='1',order='0'):
    prev=base.cone_proposal
    try:
        base.cone_proposal=proposal_cuda
        base.run(tag,keys,sample,cap,seed,methods,slot,exclude,order)
    finally:base.cone_proposal=prev
def work(tag='d5_subsetG',keys='d5_bestApex,mix2',sample='0',cap='200',quota='112',
         methods='anchor|axis,anchor|areas,anchor|wide,anchor|wide:axis,anchor|wide:areas,anchor|wide:axis|cal0.2,refract|wide:axis,offset123|wide:axis'):
    assert not host and not Path('models/'+tag+'.npz').exists()
    from d5_atlasrun import equal
    verify(tag+'Test','1600')
    go(tag,keys,sample,cap,'19721',methods,'-1','1','1')
    equal(tag,tag+'Equal',int(quota))
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
