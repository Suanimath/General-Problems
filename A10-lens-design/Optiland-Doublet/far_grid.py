"""Shifted irrational lattice of physical anchor-free glass and shape samples."""
from far_box import *
from far_gpu import cp,probe,groups,pace
from gpu import optimize

def collect(mode,count,quota,seed):
    P=menu(mode)
    perm=np.random.default_rng(seed).permutation(len(P))
    pairs=cp.asarray(P[perm],dtype=cp.int32)
    n=len(P);g=cp.asarray(G)
    rng=cp.random.RandomState(seed)
    shift=rng.random_sample((len(P),6))
    offset=cp.asarray(np.sqrt([2.,3.,5.,7.,11.,13.]))
    admitted=0;traced=0;rows=[];clock=time.monotonic()
    for start in range(0,count,32768):
        pace(cp)
        J=cp.arange(start,min(start+32768,count),dtype=cp.int64)
        order=J%n
        i=pairs[order]
        s=cp.mod(shift[order]+(J//n)[:,None]*offset,1.)
        z,b,h,ok,v=map_box(cp,g[i],s,mode)
        ids=cp.flatnonzero(ok);admitted+=len(ids)
        if not len(ids):continue
        pace(cp)
        z,i,b,h=z[ids],i[ids],b[ids],h[ids]
        z,y=probe(z,i,b)
        ids=cp.flatnonzero(cp.isfinite(y)&(y<600.));traced+=len(ids)
        if not len(ids):continue
        idx=ids[cp.argsort(y[ids])[:min(quota*3,768)]]
        rows.append(cp.column_stack((z[idx],i[idx],b[idx],h[idx],y[idx],groups(h[idx],z[idx]))))
    if not rows:
        meta=dict(mode=mode,tested=count,menu=n,admitted=admitted,seed=seed,traced=traced,
             screened=0,raw_min=None,elapsed=time.monotonic()-clock)
        print('no admissible samples',meta,flush=True)
        return np.zeros((0,27)),meta
    X=cp.vstack(rows)
    order=cp.argsort(X[:,24])
    # Keep strata outside the global top to retain long-distance shapes.
    keep=[order[:quota*4]]
    for k in range(13):
        if k%4==0:pace(cp)
        ids=order[X[order,25]==k]
        if len(ids):keep.append(ids[:max(quota//8,12)])
    best=X[cp.unique(cp.concatenate(keep))].get()
    meta=dict(mode=mode,tested=count,menu=n,admitted=admitted,seed=seed,traced=traced,
         screened=len(best),raw_min=float(best[:,24].min()),elapsed=time.monotonic()-clock)
    print('initial',meta,flush=True)
    return np.column_stack((best,np.full(len(best),mode))),meta

def run(tag,seed,quota,specs):
    assert tag.startswith('far_')
    clock=time.monotonic()
    print('GPU',cp.cuda.runtime.getDeviceProperties(0)['name'],flush=True)
    group=[];stats=[]
    for spec in specs:
        k,m=map(int,spec.split(','))
        a,meta=collect(k,m,quota,seed+k*10007)
        group.append(a);stats.append(meta)
    bank=np.vstack(group); z=bank[:,:9].copy();i=bank[:,9:11].astype(np.int32);s=bank[:,11].astype(np.int32)
    # Short nonlinear trust retraction on actual rays before nomination.
    C=[]
    for j in range(0,len(bank),4096):
        subset=slice(j,j+4096)
        z[subset],c=optimize(z[subset],i[subset],s[subset],[(12,.085,9)],eps=.000015,ret=True)
        C.extend(c.tolist())
        print('retract',j,min(C),round(time.monotonic()-clock,2),flush=True)
    C=np.array(C)
    order=np.argsort(C);take=[]
    for style in np.unique(bank[:,26]):
        js=order[bank[order,26]==style]
        take.append(js[:quota])
        for band in np.unique(bank[js,25]):
            take.append(js[bank[js,25]==band][:15])
    idx=np.unique(np.concatenate(take))
    ids=idx[np.argsort(C[idx])]
    np.savez('models/'+tag+'.npz',z=z[ids],i=i[ids],s=s[ids],shape=bank[ids,12:24],
             c=C[ids],start=bank[ids,:9],raw=bank[ids,24],band=bank[ids,25].astype(int),
             style=bank[ids,26].astype(int))
    report=dict(seed=seed,quota=quota,n_presented=len(bank),n_retained=len(ids),stages=stats,
             proxy_min=float(C[ids[0]]),elapsed=time.monotonic()-clock)
    Path('runs/'+tag+'_scan.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('saved',len(ids),C[ids[0]],flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4:])
