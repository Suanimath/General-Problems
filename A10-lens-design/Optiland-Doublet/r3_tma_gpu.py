"""Affine centred rays after an interval candidate list. Each choice of
an interval chart is certified to contain the correlated chart."""
from r3_tma import *
from duty import pace
import cupy as cp


def source():
    a=core(True).replace('INFINITY','__longlong_as_double(0x7ff0000000000000LL)')
    # Factor heavy model operations. Inlining them thousands of times
    # can exceed the compiler's resource budget on small batches.
    for sig in ('AM operator','AM sq(','AM root(','AM inverseAM','bool single(','bool fused(','bool open('):
        a=a.replace('DX '+sig,'__device__ __noinline__ '+sig)
    return a+'\n'+Path('r3_tma.cu').read_text()


@lru_cache(None)
def module():
    return cp.RawModule(code=source(),options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))


@lru_cache(None)
def grid():
    nodes,r,a=pupil()
    return cp.asarray(nodes),cp.asarray(r),cp.asarray(a)


def axis(x,g,fused=1):
    n=len(g)
    assert g.shape==(n,2,3) and g.flags.c_contiguous and g.dtype==np.float64
    h=cp.empty((n,48))
    pace(cp)
    module().get_function('radial')(((n*48+63)//64,),(64,),(x,g,np.int32(n),grid()[1],np.int32(fused),h))
    v=h.get()
    assert np.all(v>=0.)and np.isfinite(v).all()
    s=iv.box(0.)
    for a in v.T:s=s+iv.box(a)
    return (s*2500./9.).l


def aggregate(y):
    assert np.isfinite(y).all() and np.all(y[...,0]<=y[...,1])
    S=iv.box(0.)
    for j in range(6):S=S+iv.Interval(y[:,j,:,0],y[:,j,:,1])
    U=S*2500./9.
    c=iv.Interval(U.l[:,0],U.h[:,0])
    e=iv.Interval(U.l[:,9],U.h[:,9])
    penalty=iv.box(0.)
    for j in range(1,9):penalty=penalty+iv.box(np.maximum(-U.l[:,j],U.h[:,j]))
    bound=(c-penalty-e).l
    return np.column_stack((c.l,penalty.h,e.h,np.maximum(0.,bound),y[:,:,10,0].min(1)))


def full(x,g,fused=1,debug=False):
    nodes,_,a=grid()
    n=len(g)
    h=cp.empty((n,3,3,1024,2,19))
    result=cp.empty((n,6,11,2))
    pace(cp)
    module().get_function('expand')((144*n,),(64,),(x,g,np.int32(n),nodes,a,np.int32(fused),h))
    pace(cp)
    module().get_function('support')((n*6,),(128,),(h,nodes,np.int32(n),result))
    y=result.get()
    return aggregate(y),y,h.get()if debug else None


def check(tag='r3tmaGpuTest'):
    start=time.monotonic()
    P=catalog();x=read('runs/r3tmafull.json')
    ids=np.array(sorted(set(q['id']for q in x['rows'])))
    G0=cp.asarray(G[P[ids]])
    t=[]
    print('cases',len(ids),'compile',digest(source().encode()))
    for scale in ('1/16','1/4','1'):
        X=cp.asarray(coordinates('r3oct4t',scale))
        for f in (0,1):
            r=axis(X,G0,f)
            q,h,raw=full(X,G0,f,True)
            assert np.all(raw[...,-1]>=0.) and np.all(q[:,4]>2.999999)
            err=[]
            for u,i in zip(q,ids):
                c=next(c for c in x['rows']if c['id']==i and c['scale']==scale)['methods'][f]
                err.append(np.abs(u[:4]-[c['value'],c['gradient'],c['remainder'],max(0.,c['lower'])]))
            ed=np.max(err,axis=0)
            print(scale,f,np.min(q[:,3]),ed,round(time.monotonic()-start,3))
            assert np.max(ed)<5.e-9
            t.append(dict(scale=scale,fused=f,disagreement=ed.tolist(),axis=r.tolist(),values=q.tolist()))
    Path('runs/'+tag+'.json').write_text(json.dumps(dict(ids=ids.tolist(),tests=t,kernel=digest(source().encode()),
          seconds=time.monotonic()-start),indent=2)+'\n')


def run(entry,out,batch='32',pre='1'):
    t0=time.monotonic();step=int(batch)
    prefix=Path('runs/'+entry+'.npz')
    doc=read(prefix.with_suffix('.json'))
    assert digest(prefix.read_bytes())==doc['file']
    v=np.load(prefix)
    idx=v['ids'];P=catalog()
    assert np.array_equal(P[idx],v['pair']) and digest(P.tobytes())==doc['pairs']
    scale=doc['scale'];fscale=doc['focus_scale']
    assert doc['box']==chart(doc['origin'],scale,fscale).tolist()
    x=cp.asarray(coordinates(doc['origin'],scale,fscale))
    n=len(idx);a=np.zeros(n)
    if int(pre):
        for j in range(0,n,1024):
            a[j:j+1024]=axis(x,cp.asarray(G[P[idx[j:j+1024]]]))
    sel=np.flatnonzero(a<=doc['limit'])
    print('axis',n,len(sel),'seconds',time.monotonic()-t0)
    q=np.empty((len(sel),5));h=np.empty((len(sel),6,11,2))
    for j in range(0,len(sel),step):
        k=sel[j:j+step]
        q[j:j+step],h[j:j+step],_=full(x,cp.asarray(G[P[idx[k]]]))
        if j%(step*32)==0:print(j,len(sel),round(time.monotonic()-t0,2))
    assert np.all(q==aggregate(h))
    keep=idx[sel][q[:,3]<=doc['limit']]
    if doc['reference'] in idx:assert doc['reference'] in keep
    path=Path('runs/'+out+'.npz')
    np.savez_compressed(path,input=idx,axis=a,sel=sel,q=q,coeff=h,ids=keep,pair=P[keep])
    record=dict(input=entry,source=doc['file'],pairs=doc['pairs'],scale=scale,focus_scale=fscale,
          origin=doc['origin'],kernel=digest(source().encode()),file=digest(path.read_bytes()),
          count=n,axial_tests=bool(int(pre)),full=len(sel),limit=doc['limit'],partial=int((q[:,4]<2.999999).sum()),
          retained=len(keep),seconds=time.monotonic()-t0)
    print(record)
    path.with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':
    if len(sys.argv)==1:check()
    else:run(*sys.argv[1:])

