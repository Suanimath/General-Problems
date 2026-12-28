"""Audit the discrete root partition and per-level decisions independently
of CUDA. This checks membership, not a second implementation of ray bounds."""
from r3_focal import *
from hashlib import sha256


def encode(a):
    a=np.ascontiguousarray(a)
    return sha256(a.view(np.uint8)).hexdigest()


def count(q):return {str(k):int(n)for k,n in zip(*np.unique(q,return_counts=True))}


def folded(order,nr):
    # Regenerate groups directly from the 1024 nodes, without a GPU.
    q=pupil()[0];a=[]
    seen=set()
    for i in range(16):
        for j in range(-16,17):
            u=64*i+j%64;v=64*i+(32-j)%64
            assert u not in seen and v not in seen
            seen.update((u,v))
            x,y,w=q[u];l,b,k=q[v]
            assert w==k
            if u==v:a.append([x,x,y,y,w,0.])
            else:a.append([min(x,-l),max(x,-l),min(y,b),max(y,b),w+k,1.])
    assert seen==set(range(1024))
    a=np.array(a)
    if nr==1024:return a
    m=min(nr//2,16)
    rings=[4,7,10,13]if m==4 else [2,4,6,7,8,9,11,13] if m==8 else list(range(16))
    if order and m==16:rings=list(range(2,14))
    n=nr//(2*len(rings));step=32//n;selected=[]
    for j,i in enumerate(rings):
        for s in range(n):
            if order:k=1+int(31*((s+((j*.381966+.2)%1))/n))
            else:k=min(31,1+(13*j+3)%step+s*step)
            selected.append(33*i+k)
    assert len(np.unique(selected))==len(selected)and min(selected)>=0 and max(selected)<len(a)
    return a[selected]


def scan(tag,P,refid,root,nodes,keys):
    f=Path('runs/'+tag+'.npz')
    r=read(f.with_suffix('.json'));a=np.load(f)
    assert r['file_hash']==sha256(f.read_bytes()).hexdigest()
    assert r['reference_index']==refid and r['reference']=='r3focus'
    assert r['threshold']==LIMIT and r['tag']==tag
    assert r['initial']==len(root) and np.array_equal(root,a['start'])
    for k,v in keys.items():assert r[k]==v
    assert r['node_hashes']==nodes
    live=root;branches=0;dead=0;cuts=0
    last=None
    for j,row in enumerate(r['history']):
        idx='d%02d'%j
        assert row['j']==j
        if j:
            col=a[idx+'_axis']
            assert col.shape==live.shape and np.all((col>=-1)&(col<=3))
            h=col>=0;branches+=int(h.sum())
            parent=np.concatenate([live,live[h]])
        else:parent=live
        code=a[idx+'_code']
        assert np.all((code>=0)&((code<=23)|(code==29)))
        assert code.shape==parent.shape and row['scheduled']==len(parent)
        assert row['parent_hash']==encode(parent)and count(code)==row['counts']
        assert sum(row['cover'].values())==len(parent)
        assert all(int(k)==0 or row['counts'][k]>=v for k,v in row['cover'].items())
        cuts+=len(code);dead+=int(np.count_nonzero(code))
        live=parent[code==0]
        assert row['live']==len(live) and row['ids_hash']==encode(live)
        assert row['pairs']==len(np.unique(live))
        if idx+'_boxes'in a.files:
            b=a[idx+'_boxes']
            assert row['bound_hash']==encode(b)
            if j:
                prev=last.copy();k=np.flatnonzero(h);p=col[h]
                g=last[k].copy();v=last[k,p]
                q=v[:,0]+.5*(v[:,1]-v[:,0])
                assert np.all((v[:,0]<=q)&(q<=v[:,1]))
                prev[k,p,1]=q;g[np.arange(len(k)),p,0]=q
                src=np.concatenate([prev,g])[code==0]
                assert np.all((src[:,:,0]<=b[:,:,0])&(b[:,:,1]<=src[:,:,1]))
            assert (b[:,:,0]<=b[:,:,1]).all()
            last=b
    assert (branches,dead,cuts)==(r['forks'],r['eliminated'],r['cuts'])
    assert dead+len(live)==len(root)+branches and len(live)==r['remaining']
    assert np.array_equal(live,a['ids']) and np.array_equal(a['pairs'],P[live])
    assert encode(a['boxes'])==row['bound_hash'] and a['boxes'].shape==(len(live),5,2)
    assert np.all(a['boxes'][:,:,0]<=a['boxes'][:,:,1])
    return (live,a['boxes'],dict(tag=tag,file_hash=r['file_hash'],manifest=sha256(f.with_suffix('.json').read_bytes()).hexdigest(),
                 roots=len(root),forks=branches,pruned=dead,live=len(live),pairs=len(np.unique(live)),
                 checks=cuts,slots=r['folded_ray_slots'],elapsed_s=r['seconds'],depth=j,kernel=r['kernel_hash']))


def setup(order):
    pair=catalog()
    P=pair[:len(pair)//2].copy()
    ref=G[load('r3focus')[1]]
    refid=int(np.flatnonzero(np.all(G[P]==ref,axis=(1,2))).item())
    keys=dict(pair_hash=encode(P),glass_hash=encode(G[unique]),prefix_hash=encode(arrays()[[0,1,3,4]]))
    h={str(j):encode(folded(order,j))for j in (8,16,32,64,128,256,512,1024)}
    # Check the omitted order directly at every available d index.
    x=exact(report('r3focus'));c,d,t=x[0],x[1],x[3]
    for k in unique:
        n=Q(G[k,1]);a=1-c*t*(n-1)/n
        assert a>0 and c-a*d<0
    return P,refid,h,keys


def run(out='r3cat_audit',prefix='r3cat',stride=64,first=0,end=64,order=1):
    t=time.monotonic();P,refid,nodes,keys=setup(order)
    assert 0<=first<end<=stride
    seen=np.zeros(len(P),np.uint8)
    docs=[];ix=[];X=[]
    for i in range(first,end):
        group=prefix+'_%03d'%i;root=np.arange(i,len(P),stride,dtype=np.int64)
        root=root[root!=refid]
        assert not seen[root].any()
        seen[root]=1
        ids,b,d=scan(group,P,refid,root,nodes,keys)
        docs.append(d);ix.append(ids);X.append(b)
        print(group,len(root),len(ids),d['pairs'],round(time.monotonic()-t,2))
    ix=np.concatenate(ix);X=np.concatenate(X)
    assert len(set(v['kernel']for v in docs))==1
    covered=bool(np.sum(seen)==len(P)-1 and seen[refid]==0)
    assert covered==(first==0 and end==stride)
    results=[]
    for i,n in zip(*np.unique(ix,return_counts=True)):
        sub=X[ix==i]
        results.append(dict(id=int(i),boxes=int(n),glass=[names[k]for k in P[i]],
                  extents=np.stack([sub[:,:,0].min(0),sub[:,:,1].max(0)],axis=-1).tolist()))
    path=Path('runs/'+out+'.npz')
    np.savez_compressed(path,ids=ix,pairs=P[ix],boxes=X)
    ledger={k:sum(v[k]for v in docs)for k in ('roots','checks','slots','forks','pruned','live','elapsed_s')}
    assert ledger['roots']+ledger['forks']==ledger['pruned']+ledger['live']
    summary=dict(covered=covered,reference='r3focus',refid=refid,threshold=LIMIT,universe=len(P),
             first=first,end=end,stride=stride,omitted_opposite_sign=len(P),spectra=len(unique),
             sha256=sha256(path.read_bytes()).hexdigest(),unresolved_pairs=len(results),
             **ledger,hashes=keys,documents=docs,live_pairs=results)
    print('full',covered,'unresolved',len(results),ledger)
    path.with_suffix('.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':run(*sys.argv[1:3],*map(int,sys.argv[3:]))

