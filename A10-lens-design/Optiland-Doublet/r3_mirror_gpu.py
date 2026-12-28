"""Run the correlated pupil proof using a rigorous reflected input partition."""
from r3_mirror import *
import r3_tma_gpu as uncompressed
from duty import pace
import cupy as cp


def source():
    return uncompressed.source()+'\n'+Path('r3_mirror.cu').read_text()


@lru_cache(None)
def module():
    return cp.RawModule(code=source(),options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))


@lru_cache(None)
def grid():
    v,k,u=tables()
    nodes,_,ang=pupil()
    return tuple(map(cp.asarray,(nodes,ang,v,k,u)))


def full(x,g,trace=False):
    nodes,ang,v,k,u=grid()
    n=len(g)
    short=cp.empty((n,3,1072,2,19))
    h=cp.empty((n,3,3,1024,2,19))
    result=cp.empty((n,6,11,2))
    pace(cp)
    module().get_function('few')(((n*3216+63)//64,),(64,),
       (x,g,np.int32(n),v,ang,short))
    pace(cp)
    module().get_function('scatter')((144*n,),(64,),(short,k,u,np.int32(n),h))
    pace(cp)
    module().get_function('support')((6*n,),(128,),(h,nodes,np.int32(n),result))
    r=result.get()
    return uncompressed.aggregate(r),r,h.get()if trace else None


def verify(tag='r3mirrorTest'):
    t=time.monotonic()
    ids=np.unique([q['id']for q in read('runs/r3tmafull.json')['rows']])
    P=catalog();g=cp.asarray(G[P[ids]])
    out=dict(partition=check(),kernel=digest(source().encode()),refs=ids.tolist(),tests=[])
    for scale in ('1/16','1/4','1'):
        x=cp.asarray(coordinates('r3oct4t',scale))
        u,_,r=full(x,g,True)
        v,_,a=uncompressed.full(x,g,1,True)
        assert np.min(u[:,4])>2.999999 and np.min(r[...,-1])>=0.
        # Both models should bracket the exact constant and all first
        # derivatives on every node. Their remainder bounds may differ.
        lo=np.maximum(a[...,0:-1:2],r[...,0:-1:2]);hi=np.minimum(a[...,1:-1:2],r[...,1:-1:2])
        assert np.all(lo<=hi)
        err=np.max(abs(u[:,:2]-v[:,:2]),axis=0)
        assert np.max(err)<1.e-7
        row=dict(scale=scale,intersect=int(lo.size),max_difference=err.tolist(),q=u.tolist(),expanded=v.tolist())
        out['tests'].append(row)
        print(scale,len(ids),row['intersect'],row['max_difference'],round(time.monotonic()-t,2))
    out['elapsed']=time.monotonic()-t
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


def run(entry,out,batch='48',cut='1'):
    t0=time.monotonic();step=int(batch)
    prefix=Path('runs/'+entry+'.npz');doc=read(prefix.with_suffix('.json'))
    assert doc['file']==digest(prefix.read_bytes())
    test=read('runs/r3mirrorTest.json')
    assert test['kernel']==digest(source().encode()) and test['partition']==check()
    v=np.load(prefix);idx=v['ids'];P=catalog()
    assert np.array_equal(P[idx],v['pair']) and digest(P.tobytes())==doc['pairs']
    scale=doc['scale'];fscale=doc['focus_scale']
    assert doc['box']==chart(doc['origin'],scale,fscale).tolist()
    x=cp.asarray(coordinates(doc['origin'],scale,fscale))
    n=len(idx);a=np.zeros(n)
    if int(cut):
        for j in range(0,n,1024):
            a[j:j+1024]=uncompressed.axis(x,cp.asarray(G[P[idx[j:j+1024]]]))
    sel=np.flatnonzero(a<=doc['limit'])
    print('axis',n,len(sel),round(time.monotonic()-t0,3))
    q=np.empty((len(sel),5));h=np.empty((len(sel),6,11,2))
    for j in range(0,len(sel),step):
        k=sel[j:j+step]
        q[j:j+step],h[j:j+step],_=full(x,cp.asarray(G[P[idx[k]]]))
        if j%(step*32)==0:print(j,len(sel),round(time.monotonic()-t0,2))
    assert np.all(q==uncompressed.aggregate(h))
    keep=idx[sel][q[:,3]<=doc['limit']]
    if doc['reference'] in idx:assert doc['reference'] in keep
    path=Path('runs/'+out+'.npz')
    np.savez_compressed(path,input=idx,axis=a,sel=sel,q=q,coeff=h,ids=keep,pair=P[keep])
    record=dict(input=entry,source=doc['file'],pairs=doc['pairs'],scale=scale,focus_scale=fscale,
          origin=doc['origin'],kernel=test['kernel'],file=digest(path.read_bytes()),
          count=n,axial_tests=bool(int(cut)),full=len(sel),limit=doc['limit'],partial=int((q[:,4]<2.999999).sum()),
          retained=len(keep),seconds=time.monotonic()-t0,mirrored=test['partition'])
    print(out,len(sel),len(keep),record['partial'],record['seconds'])
    path.with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':
    if len(sys.argv)==1:verify()
    else:run(*sys.argv[1:])

