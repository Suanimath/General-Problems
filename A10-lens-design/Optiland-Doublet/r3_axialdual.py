"""All-glass, common-sensor support bounds. BFD pre-rejections are reintroduced."""
from r3_mirror import *
import r3_tma_gpu as tm
from r3_joint_audit import loadfile
from duty import pace
import cupy as cp


def source():
    return tm.source()+'\n'+Path('r3_axialdual.cu').read_text()


@lru_cache(None)
def module():
    m=cp.RawModule(code=source(),options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
    return [m.get_function(k)for k in ('slopes','products','eliminate')]


@lru_cache(None)
def grid():
    v,k,d=tables()
    nodes,rad,a=pupil()
    assert np.array_equal(v[:16,:2],rad[:,:2])
    assert np.all(rad[:,2]>0.)
    return list(map(cp.asarray,(v,k,d,nodes,rad,a)))


def lower(x,g,axis=False,limit=.00430065,archive=False):
    shoot,reduce,eliminate=module()
    v,k,d,p,r,a=grid()
    n=len(g);count=48 if axis else 3216
    data=cp.empty((n,count,2 if axis else 4,19))
    z=cp.empty((n,1 if axis else 6,78))
    q=cp.empty((n,8));N=np.int32(n);flag=np.int32(axis)
    assert g.shape==(n,2,3) and x.shape==(8,9,2)
    pace(cp)
    shoot(((n*count+63)//64,),(64,),(x,g,N,v,a,flag,data))
    pace(cp)
    reduce((n*z.shape[1],),(64,),(data,N,k,d,p,r,flag,z))
    eliminate(((n+63)//64,),(64,),(z,N,flag,np.float64(limit),q))
    q=q.get()
    assert np.isfinite(q).all()and np.min(q[:,0])>=0.
    if archive:return q,z.get(),data.get()
    return q


def gate(entry):
    doc,inp=loadfile(entry)
    assert doc['stride']==1 and doc['offset']==0 and doc['mode']==1
    P=catalog()
    assert doc['pairs']==digest(P.tobytes()) and np.array_equal(inp['index'],np.arange(len(P)))
    assert doc['box']==chart(doc['origin'],doc['scale'],doc['focus_scale']).tolist()
    code=inp['code'];assert set(np.unique(code))<={-1,0,1,2,3,4}
    # Code 3 used the previous narrow sensor interval in the BFD test.
    # Only the power signs and F-C displacement are independent of refocus.
    keep=np.flatnonzero((code<=0)|(code==3))
    X=coordinates(doc['origin'],doc['scale'],doc['focus_scale'])
    return doc,P,keep,X


def pilot(name='r3dualCheck',entry='r3cp1'):
    t=time.monotonic()
    doc,P,idx,x=gate(entry);limit=doc['limit']
    picks=np.array([doc['reference'],473365,481331,482465],int)
    assert np.isin(picks,idx).all()
    trial=np.sort(np.random.default_rng(9176).choice(idx,min(len(idx),4096),replace=False))
    samples=cp.asarray(G[P[picks]])
    checks=[]
    for factor in (0,1):
        y=x.copy();y[:,1:]*=factor
        X=cp.asarray(y)
        a,az,ar=lower(X,samples,True,limit,True)
        b,bz,br=lower(X,samples,False,limit,True)
        assert np.all(a[:,7]==1.)and np.all(b[:,7]==1.)
        assert np.all(a[:,1]>2.9999)and np.all(b[:,1]>2.9999)
        assert np.all(a[:,0]<=b[:,3]) and np.all(b[:,0]<=b[:,3])
        # The zero-width case is centred at 100.994 mm. The incumbent
        # at 101 mm is covered by the original, uncollapsed chart only.
        if factor:assert b[0,0]<=limit
        else:
            assert y[7,0,1]<101. and b[0,2]<=.00431 and b[0,3]>=.00430
        if not factor:
            assert np.max(b[:,3]-b[:,0])<1.e-7
            assert np.max(a[:,3]-a[:,0])<1.e-7
        checks.append(dict(variation=factor,axis=a.tolist(),full=b.tolist(),efl_center=y[7,0].tolist()))
        print('scale',factor,'bounds',b[:,0],'centre',b[:,2])
        if factor:
            path=Path('runs/'+name+'.npz')
            np.savez_compressed(path,indices=picks,chart=y,ar=ar,az=az,br=br,bz=bz)
    u=lower(X,cp.asarray(G[P[trial]]),True,limit)
    j=np.flatnonzero(u[:,0]<=limit)
    w=np.empty((len(j),8))
    for start in range(0,len(j),48):
        sl=slice(start,start+48)
        w[sl]=lower(X,cp.asarray(G[P[trial[j[sl]]]]),False,limit)
    hist=[len(idx),len(trial),len(j),int((w[:,0]<=limit).sum())]
    misses=[int((data[:,1]<2.999999).sum())for data in (u,w)]
    print('trial',hist,misses,round(time.monotonic()-t,1))
    result=dict(entry=entry,source=doc['file'],kernel=digest(source().encode()),partition=check(),checks=checks,
        histogram=hist,partial=misses,picks=picks.tolist(),file=digest(path.read_bytes()),seconds=time.monotonic()-t)
    path.with_suffix('.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


def run(entry,name,first='0',end='64',stride='64',batch='48',chunk='1024'):
    t=time.monotonic()
    doc,P,idx,x=gate(entry);limit=doc['limit']
    test=read('runs/r3dualCheck.json')
    assert test['kernel']==digest(source().encode()) and test['partition']==check()
    first,end,stride,batch,chunk=map(int,(first,end,stride,batch,chunk))
    assert 0<=first<end<=stride
    X=cp.asarray(x)
    common=dict(input=entry,origin=doc['origin'],scale=doc['scale'],focus_scale=doc['focus_scale'],
        source=doc['file'],kernel=test['kernel'],device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
        count=len(idx),stride=stride,limit=limit,physical_indices=digest(idx.tobytes()))
    for j in range(first,end):
        key=name+'_%03d'%j
        path=Path('runs/'+key+'.npz')
        sub=idx[j::stride];meta=dict(common,offset=j,tag=key,size=len(sub))
        if path.with_suffix('.json').exists():
            r,arr=loadfile(key)
            assert all(r[h]==v for h,v in meta.items()) and np.array_equal(arr['id'],sub)
            print(key,'reuse');continue
        a=np.empty((len(sub),8))
        for i in range(0,len(sub),chunk):
            sl=slice(i,i+chunk);a[sl]=lower(X,cp.asarray(G[P[sub[sl]]]),True,limit)
        sel=np.flatnonzero(a[:,0]<=limit)
        v=np.empty((len(sel),8))
        for i in range(0,len(sel),batch):
            sl=slice(i,i+batch);v[sl]=lower(X,cp.asarray(G[P[sub[sel[sl]]]]),False,limit)
        keep=sub[sel][v[:,0]<=limit]
        if doc['reference']in sub:assert doc['reference']in keep
        np.savez_compressed(path,id=sub,axis=a,sel=sel,full=v,keep=keep)
        meta.update(screen=len(sel),remain=len(keep),file=digest(path.read_bytes()),
            partial=[int((data[:,1]<2.999999).sum())for data in (a,v)],elapsed=time.monotonic()-t)
        path.with_suffix('.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
        print(key,len(sub),len(v),len(keep),meta['partial'],round(meta['elapsed'],2))


if __name__=='__main__':
    if len(sys.argv)==1:pilot()
    else:run(*sys.argv[1:])

