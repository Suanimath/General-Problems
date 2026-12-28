"""Implicit geometric lift plus the optimal length-line field correction.
The only material inputs are the locked F,d,C table. No relaxed glass is
evaluated, and the prefilter's real rays use one common sensor.
"""
from r3_bridge_gpu import *
from r3_moments import surfaces
from r3_bend import small


def text():
    a=Path('r3_split.cu').read_text().split('extern "C"')[0]
    a=a.replace('j<6;j++','j<9;j++').replace('100.99995','100.999997')
    assert 'j<9;j++'in a and '100.999997'in a
    b=Path('r3_generate.cu').read_text().split('HD void parameters')[0]
    return '\n'.join([Path(p).read_text()for p in ('model.cpp','r3_sextic.cu')]+[a,b,Path('r3_incidence.cu').read_text()])


@lru_cache(None)
def engine():
    mod=cp.RawModule(code=text(),options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
    return mod.get_function('dualaxis'),cp.asarray(G),cp.asarray(small())


def package(key):
    c,t,g=data(key)
    f=para(c,t,g)[3];c=c*f;t=t/f
    n,m=g[:,1]
    q=((n-1.)/(m-1.))*((g[1,0]-g[1,2])/(g[0,0]-g[0,2]))
    A,w,P,S,h,j=surfaces(c,t,n,m)
    x,r,v=np.array(j)[1:4,0]
    a,b=np.array(h)[1:3,0]
    axial,field=np.array([-x/n,x/n-r,q*(r-v/m),q*(1.+v/m)])@np.array(h)
    sphere,coma=(A.T@(w[:,None]*A))[0]
    return np.array([x,t[0]/n,b,t[2]/m,axial,sphere,field,coma]),(r,v)


def run_part(pair,params,arms=2,debug=False):
    fun,table,nodes=engine()
    B=len(pair);shared=int(params.ndim==1)
    assert pair.dtype==np.int32 and pair.flags.c_contiguous
    assert params.dtype==np.float64 and params.flags.c_contiguous
    assert params.shape==((8,)if shared else (B,8))
    values=cp.zeros((B,arms,24))
    counts=cp.zeros((B,arms,2),dtype=cp.int32)
    probe=cp.empty((B if debug else 1,14))
    pace(cp)
    fun(((B+63)//64,),(64,),(table,cp.asarray(pair),cp.asarray(params),nodes,np.int32(B),
        np.int32(shared),np.int32(arms),np.int32(debug),values,counts,probe))
    return values,counts,probe


def test():
    keys=[r['key'] for r in read('runs/r3lastangle.json')]
    P=np.array([load(k)[1]for k in keys],dtype=np.int32)
    params,ref=map(np.stack,zip(*(package(k)for k in keys)))
    x,c,h=[d.get()for d in run_part(P,params,2,True)]
    results=[]
    for k,name in enumerate(keys):
        n=int(h[k,13]);roots=h[k,7:7+n];r,v=ref[k]
        assert n>0 and np.min(abs(roots-v))<1.e-6,(name,v,roots)
        assert c[k,0,1]>0 and c[k,1,1]>0,(name,c[k])
        print(name,n,ref[k],'retained',x[k,0,3:5],x[k,:,0],x[k,1,6])
        results.append(dict(key=name,energy=x[k,:,1].tolist(),roots=roots.tolist(),
                    target=ref[k].tolist(),count=c[k,:,1].tolist()))
    rng=np.random.default_rng(13843)
    N=4096
    samples=[]
    for rev,key in enumerate(('r3split0','r3split1')):
        PP=pairs(rev)
        Q=PP[rng.choice(len(PP),N,replace=False)]
        base=package(key)[0]
        T=base+rng.uniform(-1.,1.,(N,8))*np.array([.1,.09,.07,.11,.018,.55,.03,.26])
        C,K,H=[a.get() for a in run_part(Q,T,2,True)]
        samples.append([Q,T,C,K,H])
    arrays=dict(zip(['pairs','input','raw','counts','probe'],map(np.concatenate,zip(*samples))))
    path=Path('runs/r3incidence_probe.npz')
    np.savez_compressed(path,**arrays,fixture_P=P,fixture_params=params,fixture_raw=x)
    report=dict(samples=N*2,sha256=sha256(path.read_bytes()).hexdigest(),kernel=sha256(text().encode()).hexdigest(),
              fixtures=results,valid=(arrays['counts'][:,:,1]>0).sum(0).tolist())
    path.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report['valid'])


if __name__=='__main__' and sys.argv[1:2]==['test']:test()



def proposals(tag,key,top=512,spec=None,step=32768,arms=2):
    start=time.monotonic()
    P=pairs(base_order(key))
    u=package(key)[0] if spec is None else np.asarray(spec,dtype=np.float64)
    assert len(u)==8 and u[0]<0.
    rank=[];z=[];which=[];counts=np.zeros((2,7),np.int64);nphys=np.zeros((arms,7),np.int64)
    for j in range(0,len(P),step):
        data,stats,_=run_part(P[j:j+step],u,arms)
        C=stats.get()
        counts[0]+=np.bincount(C[:,0,0],minlength=7)
        for k in range(arms):nphys[k]+=np.bincount(C[:,k,1],minlength=7)
        # Keep every score for an exact tournament rank, and a stable
        # secondary key from the catalogue order in the final merge.
        raw=data[:,:,0].get()
        rank.append(raw)
        order=np.argsort(raw,axis=0,kind='stable')[:top]
        z.append(data[cp.asarray(order),cp.arange(arms)].get())
        which.append(j+order)
    elapsed=time.monotonic()-start
    val=np.concatenate(rank);X=np.concatenate(z);ids=np.concatenate(which)
    known=np.flatnonzero((P==load('r3focus')[1]).all(axis=1))
    records=[]
    for k in range(arms):
        ix=np.lexsort((ids[:,k],X[:,k,0]))[:top]
        out=X[ix,k];sel=ids[ix,k];p=P[sel]
        good=val[:,k]<1.e29;valid=int(good.sum())
        assert np.isfinite(val[:,k]).all()
        assert np.all(out[:,0]==val[sel,k])
        assert np.array_equal(sel,np.argsort(val[:,k],kind='stable')[:top])
        token=tag+str(k)
        rank=None
        if len(known)and good[known[0]]:rank=int(np.sum(val[:,k]<val[known[0],k]))+1
        n=min(top,valid)
        print(token,key,'valid',valid,'known',rank,'best',out[0,:2],[names[j]for j in p[0]],round(elapsed,3))
        cfg=dict(tag=token,reference=key,mode=3+k,ordering=base_order(key),size=len(P),valid=valid,
            starts_requested=top,count=n,hash=digest(P),valid_hash=digest(val[:,k]),
            v_roots=counts[0].tolist(),noptical=nphys[k].tolist(),source=sha256(text().encode()).hexdigest(),
            parameters=u.tolist(),pupil=small().tolist(),best_pair=[names[j]for j in p[0]],
            incumbent_rank=rank,known_pair_included=bool(rank and rank<=top),
            seconds=elapsed,time_shared_with_sibling=bool(arms>1),
            device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
        assert n>0
        z=out[:n,7:16].copy();s=out[:n,16].astype(np.int32)
        assert (s==10).all() and np.max(abs(z[:,8]-.999997))<1.e-10
        z[:,8]=.999997
        np.savez_compressed('models/'+token+'_seeds.npz',z=z,i=p[:n],s=s,id=sel[:n],values=out[:n])
        Path('runs/'+token+'.json').write_text(json.dumps(cfg,indent=2)+'\n')
        records.append(cfg)
    return records


def campaign(tag,key,top=512):
    from r3_bridge_fit import train
    doc=proposals(tag,key,top)
    if min([v['count']for v in doc])==top:train(tag,2,top)
    else:print('insufficient',tag,key,[v['count'] for v in doc])


if __name__=='__main__' and sys.argv[1:2]!=['test']:
    campaign(*sys.argv[1:3],*map(int,sys.argv[3:]))

