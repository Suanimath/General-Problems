"""Mandatory quadrature points at every active focal interval.
Real spherical refraction with all orders retained. Failed enclosures
remain in the archive and are never counted as eliminations.
"""
from d5_frame import *
def pairs_of_nodes(n):
    # Each point appears once. A pair of mandatory points can be used
    # by replacing their scores by the projection on the antisymmetric
    # horizontal and symmetric vertical part. Reflect about the y,z plane.
    p=pupil()[0];t=np.arange(-16,17)
    i=(64*np.arange(16)[:,None]+(t%64)[None,:]).ravel()
    j=(64*np.arange(16)[:,None]+((32-t)%64)[None,:]).ravel()
    equal=i==j;assert np.array_equal(np.sort(np.r_[i,j[~equal]]),np.arange(len(p)))
    x,y,w=p[i].T;u,v,e=p[j].T
    assert np.array_equal(w,e)
    u=np.where(equal,x,-u)
    table=np.column_stack([np.minimum(x,u),np.maximum(x,u),np.minimum(y,v),np.maximum(y,v),
            np.where(equal,w,w*2.),np.where(equal,0.,1.)])
    assert np.max(table[:,1]-table[:,0])<2.e-15 and np.max(table[:,3]-table[:,2])<2.e-15
    if n==1024:return table
    assert n in (8,16,32,64,128,256,512)
    h=min(16,n//2)
    ring=([4,7,10,13] if h==4 else ([2,4,6,7,8,9,11,13]if h==8 else np.arange(16)))
    size=n//(2*h);step=32//size
    angle=np.minimum(31,1+(np.arange(h)*13+3)[:,None]%step+step*np.arange(size)[None,:])
    ix=(33*np.array(ring)[:,None]+angle).ravel()
    assert len(set(ix))==len(ix) and np.all(table[ix,5]==1.)
    return np.ascontiguousarray(table[ix])
def joint():
    return source(Path('d5_framespot.h').read_text())
def field(P,ii,f,s,n=16,fields=1,jet=1,dev=False,limit=.0043005729001,src=None):
    if src is None:src=joint()
    lib=build(src,dev)
    table=pairs_of_nodes(n)
    p,g,a,h,t=[np.ascontiguousarray(v,float)for v in [P,G,pupil()[2],f,s]]
    m=np.ascontiguousarray(ii,np.int32);B=len(m)
    assert fields in (1,2) and s.shape==(B,12) and m.shape==f.shape==(B,2)
    out=np.full(B,-1,np.int32);val=np.zeros(B)
    if dev:
        import cupy as cp
        fn=lib.get_function('frame_spot');k,l,u,v=map(cp.asarray,[p,g,a,table])
        threads=min(128,max(32,1<<int(np.ceil(np.log2(3*len(table))))))
        batch=max(16,min(2048,16384//n))
        for start in range(0,B,batch):
            sl=slice(start,start+batch);pairs,boxes,prev=map(cp.asarray,[m[sl],h[sl],t[sl]])
            b=len(pairs);codes=cp.full(b,-1,cp.int32);lb=cp.zeros(b)
            pace(cp)
            fn((b,),(threads,),(k,l,pairs,u,v,*map(np.int32,[len(table),0,b,jet,fields]),
                boxes,prev,np.float64(limit),codes,lb))
            out[sl]=codes.get();val[sl]=lb.get()
    else:
        ptr=ct.c_void_p;J=ct.c_int
        fn=lib.frame_spot
        fn.argtypes=[ptr]*5+[J]*5+[ptr]*2+[ct.c_double]+[ptr]*2
        fn.restype=None
        fn(*(v.ctypes.data for v in (p,g,m,a,table)),len(table),0,B,jet,fields,h.ctypes.data,t.ctypes.data,
                limit,out.ctypes.data,val.ctypes.data)
    assert not np.any(out<0) and np.isfinite(val).all()
    assert np.min(val,initial=0.)>=0. and np.all(val[(out>0)&(out<90)]>limit)
    return out,val
def readset(src):
    data=json.loads(Path('runs/'+src+'.json').read_text())
    f=Path('runs/'+src+'.npz')
    assert hashlib.sha256(f.read_bytes()).hexdigest()==data['archive']
    v=np.load(f)
    if 'history'in data:
        return data,v['ids'],v['pairs'],v['f'],v['info']
    flag=v['flags'];mask=(flag==0)|(flag>=90)
    assert not np.any(flag>=90) and np.array_equal(v['ids'],v['allids'][mask])
    return data,v['ids'],v['pairs'],v['f'],v['info']
def check(tag='d5_spot',src='d5_frame',size='20'):
    data,ids,pairs,F,rr=readset(src);rng=np.random.default_rng(117)
    P,cat,index=materials(data['tags'])
    ix=np.unique(np.r_[np.flatnonzero(ids==index),rng.choice(len(ids),min(len(ids),int(size)),replace=False)])
    K=ids[ix];I=pairs[ix];dev=os.getenv('DEVICE_RMS')=='gpu'
    assert np.array_equal(cat[K],I)
    tic=time.monotonic();rows=[]
    T=params(np.broadcast_to(P,(len(I),8)),I,1)
    r,y,c=roots(T,1,gap=True)
    assert np.array_equal(r,np.arange(len(I)))
    for lo,hi in [(101.,101.),(99.,101.)]:
        f=np.tile([lo,hi],(len(K),1))
        ok,s=axis(P,I,f,radii(),dev,1.e6)
        assert np.all(ok==0)
        X=recover(y,I,.5*(lo+hi))
        truth=np.array([ref.trace(x,i,10,16,32)[0]for x,i in zip(X,I)])
        exact=np.einsum('nk,nk->n',truth,truth)
        for n,fields in [(8,1),(128,2),(1024,2)]:
            for method in (0,1):
                flags,vals=field(P,I,f,s,n,fields,method,dev,1.e6)
                j=int(np.flatnonzero(index==K)[0])
                row=dict(lo=lo,hi=hi,rays=n,fields=fields,jet=method,exceed=int(sum(vals>.0043005729001)),
                         valid=int(sum(flags==0)),count=len(K),min_margin=float((exact-vals).min()),
                         anchor=float(vals[j]),observed=float(exact[j]),
                         gap_fraction=np.quantile(vals/np.maximum(1.e-12,exact),[0,.25,.5,.75,1.]).tolist())
                rows.append(row)
                print(lo,hi,n,method,row['valid'],row['exceed'],round(vals[j],11),round(row['gap_fraction'][2],6),flush=True)
                assert np.all(vals<exact+1.e-9)
                if n==1024 and lo==hi:
                    assert np.all(flags==0) and np.min(vals/exact)>.998
    Path('runs/'+tag+'.json').write_text(json.dumps(dict(seed=117,rows=rows,elapsed=time.monotonic()-tic,
         device=dev,src=src,signature=hashlib.sha256(joint().encode()).hexdigest()),indent=1)+'\n')
def divide(X):
    F=np.repeat(X,2,0);m=X.mean(1)
    F[::2,1]=m;F[1::2,0]=m
    assert np.min(F[:,1]-F[:,0])>0
    return F
def screen(tag='d5_spotS',src='d5_frame',steps='8x1j,16x1j,64x2j,a,256x2j,1024x2j',cap='140000'):
    assert not Path('runs/'+tag+'.json').exists()
    data,ids,I,f,y=readset(src)
    P,cat,index=materials(data['tags'])
    assert np.array_equal(I,cat[ids])
    candidates=len(ids);dev=os.getenv('DEVICE_RMS')=='gpu'
    tic=time.monotonic();hw='CPU reference'
    if dev:
        import cupy as cp
        hw=cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
    limit=data['limit'];histories=[]
    description=dict(tags=data['tags'],src=src,source_digest=data['archive'],target=P.tolist(),limit=limit,steps=steps,
      signature=hashlib.sha256(joint().encode()).hexdigest(),index=index,hardware=hw,rows=len(ids),
      source_order=digest(ids),source_intervals=digest(f),history=histories)
    for stage in steps.split(','):
        if stage=='a':
            if len(ids)*2>int(cap):break
            f=divide(f);ids=np.repeat(ids,2);I=cat[ids]
            flags,y=axis(P,I,f,radii(),dev,limit)
            values=y[:,3]
            assert not np.any(flags>=90)
        else:
            jet=int(stage.endswith('j'))
            n,l=map(int,stage.rstrip('j').split('x'))
            flags,values=field(P,I,f,y,n,l,jet,dev,limit)
        if np.any(ids==index):
            champion=ids==index
            assert np.any((flags==0)&champion&(f[:,1]>=101.))
            anchor=float(values[champion&(f[:,1]>=101.)][0])
        else:anchor=None
        keep=(flags==0)|(flags>=90)
        row=dict(step=stage,flags=hist(flags),cases=int(len(flags)),pairs=len(np.unique(ids)),best_bound=float(values.min()),
                  remain=int(keep.sum()),anchor=anchor,codes=digest(flags),lower=digest(values),
                  remaining_pairs=len(np.unique(ids[keep])),intervals=digest(f[keep]),elapsed=time.monotonic()-tic)
        if stage!='a':row['nodes']=digest(pairs_of_nodes(n))
        print(stage,len(flags),hist(flags),row['remaining_pairs'],anchor,round(row['elapsed'],2),flush=True)
        histories.append(row)
        ids,I,f,y=[v[keep]for v in (ids,I,f,y)]
        q=Path('runs/'+tag+'.npz');w=q.with_suffix('.tmp.npz')
        np.savez_compressed(w,ids=ids,pairs=I,f=f,info=y)
        w.replace(q)
        description.update(archive=hashlib.sha256(q.read_bytes()).hexdigest(),unique=len(np.unique(ids)),
                 retained=len(ids),examples=[pair(i) for i in cat[np.unique(ids)[:12]]])
        Path('runs/'+tag+'.json').write_text(json.dumps(description,indent=1)+'\n')
        if not len(ids):break
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])

