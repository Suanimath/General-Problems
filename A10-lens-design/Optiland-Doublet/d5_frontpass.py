"""Breadth first coverage. Each cut removes an entire enclosure.
Cases with unresolved Snell or denominator intervals are retained.
"""
from d5_frontgrid import *
def split(X,units):
    gap=X[:,:,1]-X[:,:,0]
    col=np.argmax(gap/np.array(units)[None,:],1)
    row=np.arange(len(col));v=X[row,col].mean(1)
    assert np.all(X[row,col,0]<v)and np.all(v<X[row,col,1])
    Z=np.repeat(X,2,0)
    Z[2*row,col,1]=v;Z[2*row+1,col,0]=v
    return Z,hist(col)
def textdigest(c):return hashlib.sha256(c.encode()).hexdigest()
def reuse(src,signature=True):
    cfg=json.loads(Path('runs/'+src+'.json').read_text())
    dest=Path('runs/'+src+'.npz')
    if signature:assert cfg['signature']==textdigest(code())
    assert hashlib.sha256(dest.read_bytes()).hexdigest()==cfg['archive']
    with np.load(dest)as d:ids,X=d['ids'],d['boxes']
    last=cfg['history'][-1]
    assert digest(X)==last['boxes'] and digest(ids)==last['ids']
    return cfg,ids,X
def run(tag='d5_frontA',src='anchor',levels='18',stages='0:15:3:0,5:8:7:0,10:6:16:0',
        units='1,.17,6',cap='4800',limit='0.0043005729001'):
    assert not Path('runs/'+tag+'.json').exists()
    tic=time.monotonic();dev=os.getenv('DEVICE_RMS')=='gpu'
    p,cat,j=records();limit=float(limit)
    if src=='anchor':
        ids=np.array([j],np.int32);X=wide(len(ids))
    elif src.startswith('seq/'):
        lo,size=map(int,src[4:].split('/'))
        ids=np.arange(lo,min(lo+size,len(cat)),dtype=np.int32);X=wide(len(ids))
    elif src.startswith('sample/'):
        seed,n=map(int,src[7:].split('/'))
        ids=np.unique(np.r_[j,np.random.default_rng(seed).choice(len(cat),n,replace=False)]).astype(np.int32)
        X=wide(len(ids))
    elif src.startswith('set/'):
        ids=np.array(list(map(int,src[4:].split(','))),np.int32);X=wide(len(ids))
    else:
        prev,ids,X=reuse(src)
        assert prev['limit']>=limit and prev['target']==p.tolist() and prev['catalog']==digest(cat)
    hw='CPU reference'
    if dev:
        import cupy as cp
        hw=cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
    orig=len(ids);units=list(map(float,units.split(',')));assert len(units)==3 and min(units)>0.
    opts=[list(map(int,r.split(':')))for r in stages.split(',')]
    assert opts[0][0]==0
    levels=int(levels);cap=int(cap);histories=[];pos=reference()
    cfg=dict(src=src,signature=textdigest(code()),target=p.tolist(),catalog=digest(cat),units=units,cap=cap,
        anchor=j,anchor_position=pos.tolist(),limit=limit,stages=stages,levels=levels,hardware=hw,rows=orig,
        inputs=digest(ids),initial=digest(X),history=histories)
    keepanchor=np.any((ids==j)&np.all((X[:,:,0]<=pos)&(X[:,:,1]>=pos),1))
    for depth in range(levels+1):
        if not len(ids)or(depth>0 and 2*len(ids)>cap):break
        distribution={}
        if depth:
            X,distribution=split(X,units);ids=np.repeat(ids,2)
        _,steps,used,n=max(v for v in opts if v[0]<=depth)
        f,Z,w=testbox(p,cat[ids],X,steps,used,n,2,limit,dev)
        mask=(f==0)|(f>=90)
        X=Z[mask];ids=ids[mask]
        if keepanchor:
            a=(ids==j)&np.all((X[:,:,0]<=pos)&(X[:,:,1]>=pos),1)
            assert a.any() and np.all(f[mask][a]>=0)
            floor=float(np.max(w[mask][a,:2]))
        else:floor=None
        box=np.stack((np.min(X[:,:,0],0),np.max(X[:,:,1],0)),1) if len(X) else None
        row=dict(level=depth,input=len(f),flags=hist(f),remain=int(mask.sum()),materials=len(np.unique(ids)),
                splits=distribution,ids=digest(ids),boxes=digest(X),anchor_bound=floor,
                hull=box.tolist() if box is not None else None,elapsed=time.monotonic()-tic)
        histories.append(row)
        print(depth,n,len(f),row['flags'],'->',len(ids),row['materials'],
            np.round(np.ptp(box,axis=1),6).tolist()if box is not None else None,
            round(floor or 0.,8),round(row['elapsed'],2),flush=True)
    path=Path('runs/'+tag+'.npz')
    np.savez_compressed(path,ids=ids,boxes=X)
    cfg.update(archive=hashlib.sha256(path.read_bytes()).hexdigest(),elapsed=time.monotonic()-tic)
    Path('runs/'+tag+'.json').write_text(json.dumps(cfg,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
