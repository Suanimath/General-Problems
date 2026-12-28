"""Partition all admissible pairs into disjoint shards by ordinal.
Each shard stores the decision for every root and every visited child,
and a digest over the actual outward-rounded boxes at each depth.
The reference pair is processed separately, without duplicating branches.
"""
from r3_fold import *


def branch(ids,X,col):
    assert len(col)==len(ids) and col.min()>=-1 and col.max()<=3
    active=np.flatnonzero(col>=0);k=col[active]
    Y=X.copy();append=X[active].copy()
    a,b=X[active,k,:].T
    mid=a+.5*(b-a)
    assert np.all((mid>=a)&(mid<=b))
    Y[active,k,1]=mid;append[np.arange(len(k)),k,0]=mid
    return np.concatenate((ids,ids[active])),np.concatenate((Y,append))


def ratio(X,prior):
    w=X[:,:4,1]-X[:,:4,0]
    R=prior[:,:4,1]-prior[:,:4,0]
    assert (R>=w).all()
    return np.prod(np.divide(w,R,out=np.ones_like(R),where=R>0),axis=1)


def schedule(j,variant):
    if variant<4:return level(j,4,3,variant)
    if j<4:return 0,0
    base={4:(6,9,12,15,17,20,15),5:(6,8,11,14,16,19,16),
          6:(7,10,13,15,17,19,15),7:(6,8,10,12,14,16,14),
          8:(7,10,12,14,16,18,14),9:(6,9,12,15,18,20,12)}[variant]
    return 16*2**sum(int(j>=r)for r in base[:6]),1+int(j>=base[6])


def encode(a):
    return sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def run_tree(dev,start,tag,depth,kind,style,skip,relax,reg,retain=0):
    raw=start.copy();prior=None;sourceids=raw
    inc=int(dev.refid in start)
    history=[];record={};t=time.monotonic()
    assert len(start)>0 and (np.diff(start)>0).all()
    total=0;leaves=0;rays=0;forks=0;first=len(start)
    for j in range(depth+1):
        name='d%02d'%j
        if j:
            if len(ids)==0:break
            col=optical_axis(X,kind)
            if skip and j>=5:col[percent<skip]=-1
            raw,prior=branch(ids,X,col)
            record[name+'_axis']=col.astype(np.int8)
            forks+=int(sum0(col>=0))
        ids,X,code=dev.launch(raw,prior,cuts=5 if not j else 3,level=3 if j<5 else 5)
        inputs=len(ids);cover=short(code)
        m,k=schedule(j,style)
        if m and inputs:
            ids,X,status=dev.image(ids,X,m,k,relax)
            code[code==0]=status
            rays+=int(inputs*k*len(dev.nodes[m])*3)
        assert (code>=0).all() and (code<=127).all()
        assert np.array_equal(raw[code==0],ids)
        if inc:dev.check(ids,X)
        total+=len(raw);leaves+=len(raw)-len(ids)
        assert leaves+len(ids)==first+forks
        if j:
            p=prior[code==0]
            assert np.all((X[:,:,0]>=p[:,:,0])&(X[:,:,1]<=p[:,:,1])&(X[:,:,0]<=X[:,:,1]))
            percent=ratio(X,p)
        record[name+'_code']=code.astype(np.int8)
        if retain:record[name+'_boxes']=X
        n=len(np.unique(ids));elapsed=time.monotonic()-t
        history.append(dict(j=j,scheduled=len(raw),cover=cover,counts=short(code),live=len(ids),pairs=n,
              grid=m,fields=k,seconds=elapsed,bound_hash=encode(X),ids_hash=encode(ids),parent_hash=encode(raw)))
        print(tag,j,len(raw),inputs,len(ids),n,round(elapsed,2),flush=True)
        if len(ids)>max(600000,len(start)*25):break
    record.update(start=sourceids,ids=ids,pairs=dev.P[ids],boxes=X)
    doc=dict(tag=tag,depth=depth,kind=kind,style=style,skip=skip,relax=relax,
        initial=first,ref_included=inc,reference=dev.key,reference_index=dev.refid,cuts=total,
        forks=forks,eliminated=leaves,remaining=len(ids),distinct=len(np.unique(ids)),
        threshold=LIMIT,folded_ray_slots=rays,history=history,regression=reg,
        device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),seconds=time.monotonic()-t,
        pair_hash=encode(dev.P),glass_hash=encode(G[unique]),prefix_hash=encode(arrays()[[0,1,3,4]]),
        kernel_hash=sha256(folded_source(dev.tight).encode()).hexdigest(),tile=dev.tile,block=dev.block,
        node_hashes={str(k):encode(v.get())for k,v in dev.nodes.items()})
    path=Path('runs/'+tag+'.npz')
    np.savez_compressed(path,**record)
    doc['file_hash']=sha256(path.read_bytes()).hexdigest()
    path.with_suffix('.json').write_text(json.dumps(doc,indent=2)+'\n')
    print('finish',tag,first,total,leaves,len(ids),rays,round(doc['seconds'],2),flush=True)
    return doc


def sum0(q):return np.sum(q,dtype=np.int64)


def run(tag='r3forest',stride=811,begin=0,end=1,depth=26,kind=11,style=1,order=1,
        tile=1,ref=1,retain=0,skip=.2,relax=.006):
    dev=Fold(1,order,32,tile)
    regression=dev.regression()
    assert regression[-1][0]<=report(dev.key)['score']<=regression[-1][1]
    assert 0<=begin<end<=stride and ref in (0,1,2)
    for offset in range(begin,end):
        start=np.arange(offset,len(dev.P),stride,dtype=np.int64)
        if ref==0:start=start[start!=dev.refid]
        elif ref==1:start=np.union1d(start,dev.refid)
        else:start=np.array([dev.refid])
        local=tag+('_%03d'%offset if ref==0 else '')
        run_tree(dev,start,local,depth,kind,style,skip,relax,regression,retain)


if __name__=='__main__':run(*sys.argv[1:2],*map(int,sys.argv[2:12]),*map(float,sys.argv[12:]))

