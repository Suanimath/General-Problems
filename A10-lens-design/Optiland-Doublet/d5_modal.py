"""Weighted finite moment continuation. Identical unweighted endpoint, real catalogue, true pupil."""
from d5_modes import *
from d5_curves import row_space
import d4_gpu as gpu
from d4_gpu import cp,pace
from d5_fit import assess
import os,time,hashlib

@lru_cache(None)
def transport():
    return cp.RawKernel(Path('d5_modal.cu').read_text(),'transport',options=('--std=c++17','--fmad=false'))
def templates(n,m):
    x,i,s=load('d4plane10')
    r,_,_=trace(x,i,s,n,m)
    O=base(n,m)[0]
    p=O[:6]@r
    a=np.linalg.norm(p)
    H=np.vstack([p/a,row_space(p)])
    T=np.vstack([H@O[:6],O[6:]])
    assert np.max(abs(T@T.T-np.eye(len(T))))<1.e-10
    assert np.max(abs(T[1:6]@r))<1.e-10
    return T,a

def configuration(kind,n,m):
    T,a=templates(n,m)
    g=np.zeros(9);w=np.ones(10)
    if kind=='control':pass
    elif kind=='isolate':
        w[:6]=2.5;g[0]=.89*a
    elif kind=='suppress':
        w[6:]=2.6
    elif kind=='colour':
        w[7:9]=.07;w[9]=.25
    elif kind=='lift':
        w[0]=.6;w[1:6]=1.65;w[6:9]=.8;w[9]=.42
    elif kind=='depth':
        w[0]=1.8;g[0]=1.4*a;w[1:6]=1.45;w[9]=.7
    else:raise ValueError(kind)
    return T,g,w

def modal(X,I,S,n,m,steps,kind,mu=.94,damp=.025,eps=1.e-5,amin=.40,limit=.84,h=2.e-7):
    assert not np.any(S==4)
    T,g,w=configuration(kind,n,m)
    matrix,goal,weights=map(cp.asarray,(T,g,w));dim=len(g)
    def warp(Y,ok,B):
        pace(cp)
        transport()((B,),(64,),(Y,matrix,goal,weights,ok,np.int32(B),np.int32(T.shape[1]),np.int32(dim)))
    B=len(X);p=cp.asarray(gpu.nodes(n,m))
    N=len(p)
    x=cp.asarray(np.ascontiguousarray(X,float))
    s=cp.asarray(S,dtype=cp.int32);L=cp.asarray(np.ascontiguousarray(G[I],float))
    reps=8
    M=18*N+25
    A=cp.zeros((B,32))
    Y=cp.empty((B,reps,M));W=cp.empty((B,reps,M-25))
    U=cp.empty((B,M));H=cp.empty((B,reps,reps))
    status=cp.empty((B,reps),np.int32)
    short=cp.empty(B,np.int32);acc=cp.zeros(B,np.int32)
    d=cp.full(B,float(damp));tar=cp.empty_like(x);cost=cp.empty(B)
    for j in range(steps):
        gpu.launch('eval4',B*reps,64,x,L,s,p,N,B,reps,eps,amin,h,Y,W,A,status)
        warp(Y,status,B*reps)
        gpu.launch('normal4',B*96,96,Y,status,H,B,reps,M,h)
        gpu.launch('trial4',B,64,x,s,Y,status,H,tar,d,B,reps,M,h,mu,limit,eps,1,0,0.)
        gpu.launch('eval4',B,64,tar,L,s,p,N,B,1,eps,amin,h,U,W,A,short)
        warp(U,short,B)
        gpu.launch('accept4',B,64,x,tar,Y,U,d,acc,B,reps,M,mu)
    gpu.launch('eval4',B,64,x,L,s,p,N,B,1,eps,amin,h,U,W,A,short)
    gpu.launch('final4',B,64,x,U,A,cost,acc,B,M,mu,steps,reps)
    X[:]=x.get()
    return cost.get(),A.get()

def test(dst='d5_transport'):
    a=np.load('models/d5_gpuToy.npz')
    X=a['z'][:36];I=a['I'][:36];S=a['s'][:36]
    A=X.copy();B=X.copy()
    c,h=modal(A,I,S,3,4,8,'control')
    d,k=gpu.solve(B,I,S,3,4,8,1.e-5,.4,.94,.025,.84)
    assert np.max(abs(A-B))<1.e-10 and np.max(abs(c-d))<1.e-11
    report=dict(identity_max=float(np.max(abs(A-B))),score_diff=float(np.max(abs(c-d))),transforms=[])
    for kind in ('isolate','suppress','colour','lift','depth'):
        T,g,w=configuration(kind,3,4)
        y=np.stack([trace(x,i,s,3,4)[0] for x,i,s in zip(X,I,S)])
        z=y@T.T
        ref=(y-z@T)*w[-1]+((z-g)*w[:-1])@T
        p=cp.asarray(np.pad(y,((0,0),(0,25))))
        transport()((len(y),),(64,),(p,cp.asarray(T),cp.asarray(g),cp.asarray(w),cp.ones(len(y),cp.int32),np.int32(len(y)),np.int32(y.shape[1]),np.int32(len(g))))
        err=float(np.max(abs(ref-p.get()[:,:-25])))
        assert err<2.e-9
        report['transforms'].append(dict(kind=kind,error=err))
    print(report,flush=True)
    Path('runs/'+dst+'.json').write_text(json.dumps(report,indent=1)+'\n')

def compare(src,tag,ks='control,lift,colour,isolate,suppress,depth',cap='256'):
    a=np.load('models/'+src+'.npz')
    h=a['cost'] if 'cost'in a else a['R'][:,0]
    take=[];seen=set()
    for j in np.argsort(h):
        if a['s'][j]==4:continue
        key=tuple(a['I'][j])+(int(a['s'][j]),)
        if key in seen:continue
        seen.add(key);take.append(j)
        if len(take)>=int(cap):break
    count=len(take)
    arms=ks.split(',')
    rows=[];log=[];t0=time.monotonic()
    order=np.random.default_rng(2881).permutation(len(arms))
    for idx in order:
        name=arms[idx]
        X=a['z'][take].copy();I=a['I'][take];S=a['s'][take].astype(np.int32)
        c,meta=modal(X,I,S,3,4,32,name,mu=1.5)
        stages=[(float(c.min()),int(meta[:,30].sum()))]
        mid=c
        for n,m,steps,mu,d,e in [(3,5,27,2.5,.012,1.e-5),(5,7,25,14.,.005,1.e-6),(7,9,21,130.,.003,2.e-7)]:
            c,meta=gpu.solve(X,I,S,n,m,steps,e,.40,mu,d,.84)
            stages.append((float(c.min()),int(meta[:,30].sum())))
        ix=np.argsort(c);j=ix[0]
        info=dict(arm=name,stages=stages,n=count,calls=sum(r[1]for r in stages),winner=[names[v]for v in I[j]],
            slot=int(S[j]),lowest=float(min(c)),slack=float(meta[j,27]),
            below_005=int((c<.005).sum()),checks=assess(X,I,S,ix,5),elapsed=time.monotonic()-t0)
        print(name,info['lowest'],info['winner'],info['slot'],info['below_005'],info['elapsed'],flush=True)
        log.append(info)
        rows.append((X,I,S,c,meta,np.full(count,idx),np.arange(count),mid))
    X,I,S,R,meta,arm,pair,mid=map(np.concatenate,zip(*rows));ix=np.argsort(R)
    np.savez('models/'+tag+'.npz',z=X[ix],I=I[ix],s=S[ix],cost=R[ix],meta=meta[ix],arm=arm[ix],pair=pair[ix],take=take,mid=mid[ix])
    costs=np.empty((len(arms),count));costs[arm,pair]=R
    info=dict(arms=arms,details=log,source=src,source_digest=hashlib.sha256(Path('models/'+src+'.npz').read_bytes()).hexdigest(),
        precision='FP64',device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),order=order.tolist(),
        better_than_control=np.sum(costs<costs[0]-.00000001,1).tolist(),worse_than_control=np.sum(costs>costs[0]+.00000001,1).tolist())
    assert len(set(z['calls']for z in log))==1
    Path('runs/'+tag+'.json').write_text(json.dumps(info,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
