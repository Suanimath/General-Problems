"""Paired D5GC continuation in real glass. GPUQ only.
Use the same FP64 search kernels for every arm. Validate the unit
weights against the original GPU search and the CPU ray model.
"""
import os
if os.environ.get('DEVICE_RMS')!='gpu':
    raise RuntimeError('Requires GPUQ + guard.py')
from d5_colour import *
import d4_gpu as device
import time
cp=device.cp
cp.get_default_memory_pool().set_limit(size=845*1024**2)
actuator=device.module
def rawcode():
    part=Path('d5_colour.h').read_text().replace('#ifdef __CUDACC__','#if 1')
    src=device.source()
    token='if(t==0 && got<0)'
    body="""if(got==1 && !d5colour(dest,W+k*(m-NC),P,N,d5w[0],d5w[1],d5w[2],d5w[3]))got=-71;
    """
    assert src.count(token)==1
    return part+'\nextern "C" { __device__ double d5w[4]; __global__ void set_d5w(double a,double b,double c,double d){ d5w[0]=a; d5w[1]=b; d5w[2]=c; d5w[3]=d; } }\n'+src.replace(token,body+token)
@lru_cache(None)
def engine():
    return cp.RawModule(code=rawcode(),options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
def setwt(t):
    engine().get_function('set_d5w')((1,),(1,),tuple(np.asarray(t,dtype=float)))
def solve(x,i,s,n,m,steps,mu,damp,eps,weights,ret=False):
    if weights is not None:setwt(weights)
    device.module=actuator if weights is None else engine
    try:
        return device.solve(x,i,s,n,m,steps,eps,.4,mu,damp,.84,freeF=1,ret=ret)
    finally:device.module=actuator
def audit(X,I,S):
    rows=[]
    ids=np.unique(np.r_[np.linspace(0,len(X)-1,48).astype(int),
                    np.concatenate([np.flatnonzero(S==s)[:2]for s in np.unique(S)])])
    Z=X[ids];i=I[ids];s=S[ids]
    u=Z.copy();v=Z.copy()
    args=(i,s,3,5,3,2.,.02,1.e-5)
    a,f=solve(u,*args,None)
    b,g=solve(v,*args,[1.]*4)
    assert np.allclose(u,v,rtol=2.e-12,atol=2.e-12) and np.allclose(a,b,rtol=2.e-12,atol=2.e-12)
    for weights in ([1.]*4,[1.,4.,1.,4.],[.5,1.,.5,8.]):
        r,v,U,flag=solve(Z.copy(),i,s,4,9,0,3.,.02,1.e-5,weights,True)
        eligible=np.flatnonzero(flag==1)
        assert len(eligible)>8
        diffs=[]
        for k in eligible:
            h,m,q=chrom(Z[k],i[k],s[k],4,9,weights,e=1.e-5,amin=.4)
            dy=np.linalg.norm(h-U[k,:-25])/(1+np.linalg.norm(h))
            dg=max(abs(m-U[k,-25:])/(1+abs(m)))
            diffs.append([dy,dg])
        errors=np.max(diffs,axis=0)
        print('contrast',weights,len(diffs),errors,flush=True)
        assert max(errors)<1.e-7
        rows.append(dict(weights=weights,n=len(diffs),error=errors.tolist()))
    return dict(gpu_native_delta=float(abs(a-b).max()),cpu=rows)

def evaluate(X,I,S,stage,w):
    n,m,k,mu,damp,eps,_=stage
    A=np.empty((len(X),32));B=np.empty(len(X))
    # Identical Jacobian width for a given slot in all arms.
    for inside in (False,True):
        positions=np.flatnonzero((S==4)==inside)
        for start in range(0,len(positions),384):
            j=positions[start:start+384];x=X[j].copy()
            B[j],A[j]=solve(x,I[j],S[j],n,m,k,mu,damp,eps,w)
            X[j]=x
            assert np.all(A[j,30]==k*(9+int(inside))+1)
    return B,A
plans=[
    (3,4,35,1.8,.02,1.e-5,15),
    (4,6,36,5.,.009,4.e-6,8),
    (6,8,35,55.,.003,1.e-6,4),
    (9,15,26,370.,.0004,1.e-7,0)]
ident=[1.,1.,1.,1.]
strategies={
    'control':[ident]*4,
    'secondary':[[1.,5.,1.,5.],[1.,2.,1.,2.],ident,ident],
    'focus':[[1.,7.,1.,1.],[1.,2.,1.,2.],ident,ident],
    'centroid':[[1.,1.,1.,7.],[1.,2.,1.,2.],ident,ident],
    'off':[[1.,.125,1.,.125],[1.,.5,1.,.5],ident,ident]}
def keep(group,B,cap):
    return np.concatenate([j[np.argsort(B[j],kind='stable')[:cap]]for j in
             [np.flatnonzero(group==g)for g in np.unique(group)]])
def run(tag='d5_BPHgpu',src='d5_BPHpool'):
    t0=time.monotonic()
    path=Path('models/'+src+'.npz')
    assert not Path('models/'+tag+'.npz').exists()
    D=np.load(path)
    x,u,s,g=[D[k]for k in ('z','I','s','group')]
    report=dict(input=src,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
       shader=hashlib.sha256(rawcode().encode()).hexdigest(),plan=plans,arms=strategies,
       device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),duty=os.environ['RMS_DUTY'],
       precision='FP64',samples=len(g),audit=audit(x,u,s),stage=[])
    batches=[]
    for arm,(label,seq) in enumerate(strategies.items()):
        ix=np.arange(len(x));X=x.copy()
        history=[]
        for l,(stage,w)in enumerate(zip(plans,seq)):
            before=time.monotonic()
            B,A=evaluate(X,u[ix],s[ix],stage,w)
            a=int(np.argmin(B))
            elapsed=time.monotonic()-before
            cost=int(np.sum(A[:,30]))
            h=dict(arm=arm,label=label,index=l,start=len(X),calls=cost,aimed_nodes=cost*len(nodes(*stage[:2])),
                   elapsed=elapsed,proxy=float(B[a]),term=float(A[a,26]),min_slack=float(A[a,27]),
                   good=int((A[:,27]>=0.).sum()),winner=int(ix[a]))
            print(label,l,len(X),cost,elapsed,B[a],A[a,27],flush=True)
            history.append(h)
            if l+1<len(plans):
                j=keep(g[ix],B,stage[-1]);X=X[j].copy();ix=ix[j]
        report['stage'].append(history)
        p=np.argsort(B,kind='stable')
        rows=(X[p],u[ix[p]],s[ix[p]],g[ix[p]],ix[p],np.full_like(ix,arm),B[p],A[p])
        tmp=Path('runs/'+tag+'_arm'+str(arm)+'.npz')
        np.savez_compressed(tmp,z=rows[0],idx=rows[4],meta=rows[-1],cost=rows[-2])
        batches.append(rows)
    checked=np.array([[[a[k]for k in ('calls','aimed_nodes')] for a in v]for v in report['stage']])
    assert np.all(checked==checked[[0]])
    report['per_arm']=checked[0].sum(0).tolist()
    report['time']=time.monotonic()-t0
    X,I,S,K,J,H,B,A=map(np.concatenate,zip(*batches))
    p=np.argsort(B,kind='stable')
    np.savez_compressed('models/'+tag+'.npz',z=X[p],I=I[p],s=S[p],group=K[p],idx=J[p],arm=H[p],cost=B[p],meta=A[p])
    Path('runs/'+tag+'.json').write_text(json.dumps(report,indent=2)+'\n')
    print('budget each arm',report['per_arm'],'terminal best',B[p[0]],flush=True)
if __name__=='__main__':run(*sys.argv[1:])
