"""Matched-energy search over two real-glass libraries. Each arm
gets the same number of full direct geometry proposals per anchor.
Only the CUDA replay and full regrade can promote a candidate.
"""
from r5_tensor import *
from r5_real import atomic,check_input
import json
def banned():
    D=oldsets()
    for k in ['f4n1','f4c','f4gAlt']:D.add(tuple(qc.baseline(k)[1]))
    for k in ['r5_aware','r5_bendA','r5_otherA']:
        D.update(map(tuple,np.load('models/'+k+'.npz')['I']))
    return D
def pick(T,A,B,limit,skip):
    L,R=T;n=len(B)
    p=min(limit*8+768,len(L)*len(R))
    q=np.empty((len(L),len(R)))
    np.matmul(L,R.T,out=q)
    assert np.isfinite(q).all()
    neg=int(np.sum(q<0))
    flat=q.ravel();chosen=[]
    while True:
        j=np.argpartition(flat,p-1)[:p]
        r=j[np.argsort(flat[j],kind='stable')]
        chosen=[]
        for k in r:
            u=np.r_[A[k//n,:3],B[k%n,3:]]
            if tuple(u)in skip:continue
            chosen.append(k)
            if len(chosen)>=limit:break
        if len(chosen)>=limit or p==len(flat):break
        p=min(len(flat),p*3)
    assert len(chosen)==limit
    m=np.array(chosen);i=m//n;j=m%n
    return np.hstack([A[i,:3],B[j,3:]]),flat[m],neg
def bank(S,front,rear,dim=8,keep=36,basic=True):
    A,F,Fa,L=S.halves(front,True)
    B,R,Ra,K=S.halves(rear,False)
    mixed,add,note=factor(S,F,R,L,K,dim,keep)
    note.update(left=len(A),right=len(B),pairs=len(A)*len(B))
    if basic:out=[gram(Fa,Ra,modes(Fa,keep)),add,mixed]
    else:out=[mixed]
    return A,B,out,note
arms=['linear-h','independent-halves','coupled','coupled-FC']
def evaluate(key,grid,n,seed,penalty,reg,quota,skip):
    start=time.monotonic()
    S=KKT(key,grid,penalty,reg)
    front,rear=library(S,n,seed)
    A,B,w,note=bank(S,front,rear)
    U=KKT(key,grid,penalty,reg,boost=2.)
    C,D,w1,extra=bank(U,front,rear,basic=False)
    assert np.array_equal(A,C)and np.array_equal(B,D)
    note.update(key=key,grid=grid,n=n,seed=seed,reg=reg,eta=penalty,generate=time.monotonic()-start,extra=extra)
    results=[];info=[]
    for j,sides in enumerate(w+w1):
        P,h,neg=pick(sides,A,B,quota,skip)
        X,d,t,raw=S.gain(P)
        z=np.minimum(1.,2.2/np.maximum(1.e-14,t))
        X[:,qc.geoid]+=z[:,None]*d
        # Another real-ray check of each actual warm start before retaining
        # its direct linearized cost. The same reranking applies to all arms.
        Y,C,ok=S.evaluate(X)
        good=np.isfinite(raw) & ok
        v=np.sqrt(row2(Y))
        cost=np.where(good,np.sqrt(raw),1.e15)
        order=np.argsort(cost,kind='stable')
        info.append(dict(arm=arms[j],negative=neg,nominal=quota,direct=int(sum(good)),
            best=float(min(cost)),median=float(np.median(cost)),below=int(sum(cost<.16271161)),
            warm_min=float(np.min(v[good],initial=1.e15)),warm_median=float(np.median(v[good]))if good.any()else None))
        results.append(dict(x=X[order],I=P[order],prior=S.S.lenses(P[order]),arm=np.full(len(P),j),
                     merit=cost[order],warm=v[order],pred=h[order],travel=t[order]))
    note.update(elapsed=time.monotonic()-start,results=info)
    print(key,n,grid,reg,note['pairs'],[(q['direct'],round(q['best'],6),q['below'])for q in info],round(note['elapsed'],1),flush=True)
    return {k:np.concatenate([r[k]for r in results])for k in results[0]},note

def run(tag='r5_seamA',n='720',quota='124',size='190',mode='mini'):
    n=int(n);quota=int(quota);size=int(size)
    roots=['f4n1','f4c','p4nAfter:0','p4Long:0']
    if mode=='full':roots+=['p4nAfter:4','p4nAfter:19']+['p4Long:'+str(j)for j in (1,2,3,5,7,10)]
    opts=[(5,10.,.00025),(7,2.5,.00005)]
    if mode=='full':opts+=[(7,21.,.0012)]
    skip=banned();root=Path('runs/'+tag+'_parts');root.mkdir(exist_ok=True)
    notes=[];rows=[]
    prog=hashlib.sha256(b''.join(Path(k).read_bytes()for k in ['r5_seam.cpp','r5_seam.py','r5_tensor.py','r5_seamscan.py'])).hexdigest()
    bans=hashlib.sha256(np.asarray(sorted(skip),np.int64).tobytes()).hexdigest()
    for i,(spec,key)in enumerate(itertools.product(opts,roots)):
        k,a,b=spec
        config=json.dumps([n,quota,mode,key,k,a,b,i,prog,bans])
        seed=20261228+71425*i+int(mode=='full')
        p=root/('%03d.npz'%i)
        if not p.exists():
            data,note=evaluate(key,k,n,seed,a,b,quota,skip)
            atomic(p,**data,config=config,note=json.dumps(note))
        with np.load(p)as f:
            assert str(f['config'])==config
            notes.append(json.loads(str(f['note'])))
            rows.append({q:f[q]for q in f.files if q not in ('note','config')})
    T={q:np.concatenate([r[q]for r in rows])for q in rows[0]}
    T['index']=np.repeat(np.arange(len(rows)),quota*len(arms))
    sets=[]
    for j in range(len(arms)):
        seen=set();ids=[];counts={}
        for v in np.argsort(T['merit'],kind='stable'):
            if T['arm'][v]!=j or T['merit'][v]>1.e10:continue
            key=tuple(T['I'][v]);l=int(T['index'][v])
            if key in seen:continue
            seen.add(key)
            ids.append((counts.get(l,0),len(ids),v));counts[l]=counts.get(l,0)+1
        sets.append([v for _,_,v in sorted(ids)[:size]])
    h=min(map(len,sets));assert h>=45
    idx=np.concatenate([u[:h]for u in sets])
    record={k:v[idx]for k,v in T.items()};check_input(record)
    unique=len(np.unique(record['I'],axis=0))
    atomic(Path('models/'+tag+'.npz'),**record,names=arms)
    doc=dict(n=n,quota=quota,mode=mode,code=prog,banned=bans,panels=notes,arms=arms,cases=h,
            pair_cells=sum(u['pairs']for u in notes),count=len(idx),unique=unique)
    qc.save('runs/'+tag+'.json',doc)
    print(tag,doc['pair_cells'],h,len(idx),unique,flush=True)
if __name__=='__main__':run(*sys.argv[1:])
