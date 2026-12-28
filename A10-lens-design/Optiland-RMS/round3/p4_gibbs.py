"""Temperature sequences on a local geometry-eliminated glass model.

Uses catalogue spectral vectors exclusively. CUDA FP64. The first sweep
conditions on earlier choices but analytically relaxes the remaining
blocks. For a check, compare sampled configurations before and after a
zero-temperature sweep and replay individual minimizing updates on CPU.
"""
import numpy as np,sys,os,time,hashlib,json
from pathlib import Path
import cupy as cp
from duty import pace

def proposals(orders,K):
    # Reverse Schur elimination, the last coordinate stays equal to one.
    out=np.zeros((*orders.shape,3,19))
    H=K.copy();B=np.arange(len(orders))
    for i in reversed(range(6)):
        c=orders[:,i,None]*3+np.arange(3)
        v=H[B[:,None],c,:].copy()
        out[:,i]=v
        T=v[B[:,None,None],np.arange(3)[None,:,None],c[:,None,:]]
        R=np.linalg.solve(T,v)
        H-=v.transpose(0,2,1)@R
        H=.5*(H+H.transpose(0,2,1))
    return out
def run(key='p4rawPost',dst='p4sampler',count='24',samples='5',seed='221',shape='hot'):
    t=time.monotonic();seed=int(seed)
    data=np.load('models/'+key+'.npz')
    K=data['Q'];x0=data['v'][:,25:]
    G=data['glasspoints'];n=len(G);models=len(K)
    assert K.dtype==G.dtype==np.float64
    rng=np.random.default_rng(seed)
    alt=int(count)
    ids=np.repeat(np.arange(models),alt).astype(np.int32)
    orders=np.array([rng.permutation(6)for k in ids],dtype=np.int32)
    P=proposals(orders,K[ids])
    z=np.repeat(np.arange(len(ids)),int(samples)).astype(np.int32)
    who=ids[z]
    r=len(who)
    cfg=cp.zeros((r,6),cp.int32)
    source=Path('p4_gibbs.cu').read_text()
    fn=cp.RawKernel(source,'sweep',options=('--std=c++17','--prec-div=true','--fmad=false','--prec-sqrt=true'))
    matrix=tuple(cp.asarray(a) for a in [np.ascontiguousarray(y)for y in [x0,K,P,orders,who,z]])
    glass=cp.asarray(G)
    temperatures=[.0005,.0003,.0015,.00015,.00004,.00003,0.,0.]
    if shape=='hot':temperatures=np.array(temperatures)*16.

    if shape=='mild':temperatures=np.array(temperatures)*.16
    if shape=='fixed':temperatures=[0.]*3
    q=[];hist=[];errors=[]
    def cost(y):
        v=np.column_stack([G[y].reshape(len(y),-1)-x0[who],np.ones(r)])
        return np.einsum('bi,bij,bj->b',v,K[who],v)
    for it,temp in enumerate(temperatures):
        last=cfg.get()
        pace(cp)
        fn((r,),(128,),(glass,np.int32(n),*matrix,cfg,np.float64(temp),np.int32(it),np.int32(seed),np.int32(it==0)))
        y=cfg.get()
        assert y.min()>=0 and y.max()<n
        w=cost(y)
        if temp==0. and it>0:
            step=w-cost(last);errors.append(float(max(0.,step.max())))
            assert np.max(step)<1.e-9
            # Direct replay using the full matrix, no kernel constants.
            for b in rng.choice(r,min(40,r),replace=False):
                j=last[b].copy()
                for i in orders[z[b]][::-1 if it%2 else 1]:
                    X=np.tile(np.r_[G[j].ravel()-x0[who[b]],1.],(n,1))
                    X[:,3*i:3*i+3]=G-x0[who[b],3*i:3*i+3]
                    loss=np.sum(X*(X@K[who[b]]),1)
                    err=float(loss[y[b,i]]-loss.min())
                    assert err<1.e-10,(it,b,i,err)
                    j[i]=y[b,i]
        auc=[float(x)for x in np.quantile(w,[0.,.1,.5,.9,1.])]
        print(it,temp,np.round(auc,7),round(time.monotonic()-t,3),flush=True)
        hist.append(auc)
        if it in [0,2,4]or temp==0.:
            q.append(np.column_stack((who,np.full(r,it),w,data['library'][y])))
    values=np.vstack(q)
    order=np.argsort(values[:,2])
    ix=np.unique(values[order][:,[0,3,4,5,6,7,8]],return_index=True,axis=0)[1]
    ret=values[order[np.sort(ix)]]
    np.savez_compressed('models/'+dst+'.npz',src=key,I=ret[:,3:].astype(int),steps=ret[:,1].astype(int),anchor=ret[:,0].astype(int),rank=ret[:,2])

    doc=dict(source=key,tag=dst,seed=seed,shape=shape,models=models,catalogue=n,orders=alt,reps=int(samples),
        temperatures=list(temperatures),chains=r,proposals=len(temperatures)*6*r*n,updates=6*r*len(temperatures),
        unique_pairs=len(ret),elapsed=time.monotonic()-t,device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
        energy_trajectory=hist,nonmonotone_max=errors,hash=hashlib.sha256(source.encode()).hexdigest())
    print('retained',len(ret),doc['proposals'],doc['device'],flush=True)
    Path('runs/'+dst+'_posterior.json').write_text(json.dumps(doc,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])

