"""FP64 coverage of both element orders by quartic moment inversion.
Raw proposals use low-order d-line response targets only. Selection, unlike
inversion, traces F,d,C at every field using a common detector and real aiming.
"""
import os
host=os.getenv('DEVICE_RMS')!='gpu'
if host:
    from d5_host import gen as gen_host,native
    import platform
else:
    import d4_gpu as gpu
    from d4_gpu import cp,pace
from d5_map import *
from functools import lru_cache
import os,time,hashlib

def proposal_source():
    return '\n'.join(Path(f).read_text() for f in ('d5_quartic.h','d5_propose.cu'))

@lru_cache(None)
def genmod():
    code=proposal_source()
    return cp.RawKernel(code,'propose',options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))

def generator(epoch,seed,slot,limit=None,step=131072):
    cat=cp.asarray(G);ids=cp.asarray(unique,dtype=cp.int32)
    size=cp.zeros(1,cp.int32)
    stats=cp.zeros(16,cp.int32)
    N=len(ids)*len(ids)
    if limit is not None:N=min(N,limit)
    cap=step*4
    x=cp.empty((cap,9));I=cp.empty((cap,2),cp.int32);s=cp.empty(cap,cp.int32)
    meta=cp.empty((cap,12))
    for base in range(0,N,step):
        b=min(N-base,step)
        size.fill(0)
        pace(cp)
        genmod()(((b+127)//128,),(128,),(cat,ids,*map(np.int32,(b,base,epoch,seed,len(ids))),x,I,s,meta,stats,size,np.int32(slot)))
        n=int(size.get()[0])
        assert n<=4*b
        yield n,x[:n],I[:n],s[:n],meta[:n],stats

def probe(X,I,S,n=2,m=3,mu=.55):
    # All rays of d4_native: circular Gauss rule and three zero-weight rim checks.
    length=len(X)
    point=gpu.nodes(n,m)
    N=len(point);M=N*18+25
    p=cp.asarray(point);cat=cp.asarray(G)
    result=cp.empty((length,5))
    for base in range(0,length,6144):
        stop=min(base+6144,length)
        row=slice(base,stop)
        B=stop-base
        Y=cp.empty((B,M));W=cp.empty((B,M-25));info=cp.zeros((B,32))
        status=cp.empty(B,cp.int32)
        a=cat[I[row]]
        gpu.launch('eval4',B,64,X[row],a,S[row],p,N,B,1,0.,.4,2.e-7,Y,W,info,status)
        costs=cp.empty(B)
        gpu.launch('final4',B,64,X[row],Y,info,costs,cp.zeros(B,cp.int32),B,M,float(mu),0,1)
        result[row]=cp.stack([costs,info[:,26],info[:,27],info[:,16],status],1)
        pace(cp)
    return result

def ranks(Z,I,S,meta,R,cap):
    """Reserve distinct starts by glass, slope, Petzval and number of positive Seidel weights."""
    valid=np.flatnonzero((R[:,4]==1)&(R[:,0]<1.e6))
    if not len(valid):return valid
    sel=[]
    for neg in [True,False]:
        for s in np.unique(S[valid]):
            h=valid[((meta[valid,1]>0)==neg)&(S[valid]==s)]
            if not len(h):continue
            a=h[np.lexsort((meta[h,2],meta[h,11],meta[h,10],R[h,0]))]
            n,m=G[I[a],1].T
            u,v,w,H,P,q=meta[a,:6].T
            W=np.sign(np.stack([u,v-u/n**2,w/m**2-v,-1.-w/m**2],1)).astype(int)
            sign=W@np.array([1,2,4,8])
            # Geometrical grouping avoids rejecting every unusual shape at the initial gate.
            keys=np.stack([np.floor(4*np.arcsinh(u)),np.floor(3*np.arcsinh(v)),
                  np.floor(4*np.arcsinh(w)),np.floor(5*np.arcsinh(H-1.)),
                  np.floor(4*np.arcsinh(P)),sign],1)
            diverse=np.sort(np.unique(keys,axis=0,return_index=True)[1])
            front=np.sort(np.unique(I[a,0],return_index=True)[1])
            rear=np.sort(np.unique(I[a,1],return_index=True)[1])
            best=cap//2
            v=np.unique(np.r_[np.arange(min(len(a),best)),diverse[:cap//3],front[:cap//12],rear[:cap//12]])
            if len(v)<cap:v=np.unique(np.r_[v,np.arange(min(len(a),cap))])
            if len(v)>cap:
                cat=np.unique(np.r_[np.arange(min(len(a),best)),diverse[:cap//3],front[:cap//12],rear[:cap//12]])
                v=np.sort(np.r_[cat,np.setdiff1d(v,cat)[:cap-len(cat)]])
            sel.append(a[v])
    return np.concatenate(sel) if sel else valid[:0]

def sweep(tag='d5_toy',epochs='0,6',slot='-1',seed='62663',cap='192',lim='0'):
    epochs=[int(s) for s in epochs.split(',')]
    slot,seed,cap,lim=map(int,(slot,seed,cap,lim))
    assert not Path('models/'+tag+'.npz').exists()
    rec=dict(device=('CPU '+platform.machine() if host else cp.cuda.runtime.getDeviceProperties(0)['name'].decode()),precision='FP64',duty=os.environ['RMS_DUTY'],
            inputs=len(unique),slot=slot,seed=seed,cap=cap,limit=lim,epochs=epochs,chart=hashlib.sha256(proposal_source().encode()).hexdigest(),
            trace=hashlib.sha256(Path('d4_native.cpp').read_bytes() if host else gpu.source().encode()).hexdigest(),passes=[])
    selected=[];t0=time.monotonic()
    for e in epochs:
        print(tag,'epoch',e,'elapsed',round(time.monotonic()-t0,2),flush=True)
        attempts=used=0
        parts=[];top=1.e99
        success=0
        for b,X,I,S,H,stats in (gen_host if host else generator)(e,seed,slot,lim or None):
            attempts+=b
            if not b:continue
            if host:
                v,a=native.batch(X,I,S,2,3,0,0.,.4,.55)
                R=np.column_stack((v,a[:,26],a[:,27],a[:,16],(v<1.e19).astype(float)))
            else:
                R=probe(X,I,S).get()
            success+=int(np.sum(R[:,4]==1))
            good=np.flatnonzero((R[:,4]==1)&(R[:,0]<1.e6))
            if len(good):
                top=min(top,float(min(R[good,0])))
                used+=len(good)
                parts.append(tuple([v[good] if host else v[good].get()for v in (X,I,S,H)]+[R[good]]))
        sub=dict(epoch=e,root_stages=(stats if host else stats.get()).reshape((2,8))[:,:4].tolist(),proposals=attempts,successful=success,within_cap=used,lowest_initial=top)
        if used:
            arr=tuple(np.concatenate(a)for a in zip(*parts))
            ix=ranks(*arr,cap)
            sub['kept']=len(ix)
            selected.append(tuple(a[ix] for a in arr))
        sub['elapsed']=time.monotonic()-t0
        rec['passes'].append(sub)
        print(tag,sub,flush=True)
        if selected:
            packed=tuple(np.concatenate(a)for a in zip(*selected))
            np.savez('models/'+tag+'.partial.npz',**dict(zip(['z','I','s','H','R'],packed)))
            Path('models/'+tag+'.partial.npz').replace('models/'+tag+'.npz')
        Path('runs/'+tag+'.json').write_text(json.dumps(rec,indent=1)+'\n')
    assert selected

if __name__=='__main__':sweep(*sys.argv[1:])
