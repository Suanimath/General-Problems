"""Blind adaptive product search in a glass subcatalogue.
Atlas replays are diagnostics using the score of each stored prescription.
No replay synthesises additional shapes or provides a timing measurement.
"""
from r3_hull import *
from functools import lru_cache
from itertools import combinations
from math import comb


@lru_cache(None)
def matrices():
    a=features(0);b=features(5)
    return a,b,np.column_stack((a/np.sqrt(a.shape[1]),b/np.sqrt(b.shape[1])))


def hull(m):
    return [m[ConvexHull(t[m]).vertices]for t in matrices()[:2]]


def cover(Y,n,first=()):
    # Farthest point sampling, starting from the outermost measured
    # location or from all mandatory vertices. Input rows are local.
    if len(first):
        order=list(first)
        d=np.full(len(Y),np.inf)
        for k in order:d=np.minimum(d,((Y-Y[k])**2).sum(1))
    else:
        h=np.argmax(((Y-Y.mean(0))**2).sum(1));order=[h];d=((Y-Y[h])**2).sum(1)
    while len(order)<n:
        k=np.argmax(d);assert d[k]>0
        order.append(k);d=np.minimum(d,((Y-Y[k])**2).sum(1))
    assert len(order)==n
    return np.array(order)


def lattice(a,b):
    a,b=np.minimum(a,b).astype(np.int64),np.maximum(a,b).astype(np.int64)
    assert np.all(a!=b) and np.all(b<len(unique)) and np.all(a>=0)
    return (a*(2*len(unique)-a-1)//2+b-a-1).astype(np.int32)


def complete(m):
    a,b=np.triu_indices(len(m),1)
    return lattice(m[a],m[b])


def propose(m,rule,seed=61):
    assert np.all(m[1:]>m[:-1])
    t0=time.monotonic()
    a,b=hull(m);h=np.union1d(a,b)
    if rule=='joint':z=h
    elif rule=='spread':z=m[cover(matrices()[2][m],len(h))]
    elif rule=='sample':z=np.random.default_rng(seed).choice(m,len(h),replace=False)
    elif rule in ['raw','color']:
        v=a if rule=='raw' else b
        z=m[cover(matrices()[2][m],len(h),np.searchsorted(m,np.sort(v)))]
    else:raise ValueError(rule)
    z=np.sort(z)
    assert len(z)==len(h)==len(np.unique(z))
    return z,complete(z),time.monotonic()-t0


def stars(m,z,ids,cost,P,n=4):
    # Visit both endpoints of strong proposals, not just one Abbe class.
    picked=[]
    for i in np.lexsort((ids,cost)):
        for t in P[ids[i]]:
            if t not in picked:picked.append(t)
            if len(picked)==n:break
        if len(picked)==n:break
    assert len(picked)==n
    rev=np.full(len(G),-1,np.int32)
    rev[unique]=np.arange(len(unique),dtype=np.int32)
    a=rev[picked]
    assert np.isin(a,z).all()
    rest=np.setdiff1d(m,z,assume_unique=True)
    idx=lattice(a[:,None],rest[None,:]).ravel()
    assert len(idx)==n*(len(m)-len(z))
    return idx,np.array(picked)


def pools():
    X=np.arange(len(unique))
    vendors=np.array([names[j].split(':')[0]for j in unique])
    yield 'all',X
    for u in sorted(set(vendors)):
        if (vendors==u).sum()>=20:yield 'without_'+u,X[vendors!=u]
    yield 'without_both',X[~np.isin(vendors,['SCHOTT','SUMITA'])]
    # The folds are deliberately correlated. They test sensitivity to
    # availability within a single fixed optical problem and seed.
    for n in (900,450,225):
        for j in range(12):
            yield 'sub_%d_%02d'%(n,j),np.sort(np.random.default_rng(4913+73*n+j).choice(X,n,replace=False))


def atlas(tag):
    d=read('runs/'+tag+'_000.json')
    N=d['count'];P=np.empty((N,2),np.int32)
    stage=np.empty(N);actual=np.empty(N);seen=np.zeros(N,bool)
    for j in range(d['stride']):
        label='runs/'+tag+'_%03d'%j
        q=read(label+'.json')
        assert all(d[k]==q[k]for k in ('count','key','stride','kernel','pairs','schedule','rule'))
        assert q['hash']==hashlib.sha256(Path(label+'.npz').read_bytes()).hexdigest()
        with np.load(label+'.npz')as a:
            i=a['index']
            assert np.array_equal(i,np.arange(j,N,d['stride'])) and not seen[i].any()
            P[i]=a['pair'];seen[i]=True
            stage[i]=a['tracking'][:,0,0]
            actual[i]=np.where((a['violation']<=0.)&a['valid'],a['score'],np.inf)
    assert seen.all() and np.isfinite(stage).all() and hashlib.sha256(P.tobytes()).hexdigest()==d['pairs']
    v=np.full(len(G),-1,np.int32);v[unique]=np.arange(len(unique))
    assert np.array_equal(lattice(*v[P].T),np.arange(len(P)))
    return P,stage,actual


def choose(x,s,B):
    return x[np.lexsort((x,s[x]))[:B]]


def replay(tag='r3phyE',out='r3hullreplay'):
    t0=time.monotonic();P,s,v=atlas(tag)
    rows=[];arms=['joint','spread','sample','raw','color','pairs']
    for j,(label,m) in enumerate(pools()):
        u=complete(m);o=u[v[u].argmin()]
        if not np.isfinite(v[o]):continue
        zs,candidates,runtime=propose(m,'joint')
        budget=len(candidates)+4*(len(m)-len(zs))
        result={}
        for rule in arms:
            rng=np.random.default_rng(281395+j)
            if rule=='pairs':
                ids=rng.choice(u,budget,replace=False)
                raw=ids[:len(candidates)]
            else:
                z,raw,_=propose(m,rule,j+961)
                extra,a=stars(m,z,raw,s[raw],P)
                ids=np.r_[raw,extra]
            assert len(ids)==budget and len(np.unique(ids))==budget
            k=choose(ids,s,512);b=k[np.argmin(v[k])]
            result[rule]=dict(first=bool(o in raw),proposed=bool(o in ids),tested=bool(o in k),
                  best=int(b),relative_gap=(float(v[b]/v[o]-1.)if np.isfinite(v[b])else None))
        r=dict(label=label,size=len(m),eligible_pairs=int(np.isfinite(v[u]).sum()),possible=len(u),vertices=len(zs),
             oracle=int(o),materials=[names[k]for k in P[o]],score=float(v[o]),
             first=len(candidates),budget=budget,dense=min(512,budget),result=result)
        print(label,r['size'],r['vertices'],r['materials'],[k for k in arms if result[k]['tested']])
        rows.append(r)
    table={}
    for k in arms:
        a=[q['result'][k]for q in rows]
        g=np.array([v['relative_gap'] if v['relative_gap']is not None else 1.e6 for v in a])
        row={x:sum(v[x]for v in a)for x in ('first','proposed','tested')}
        row.update(median_rel=float(np.median(g)),mean_rel=float(g.mean()),worst_rel=float(g.max()),
            none=sum(v['relative_gap']is None for v in a))
        print(k,row);table[k]=row
    obj=dict(tag=tag,case_count=len(rows),rows=rows,summary=table,seconds=time.monotonic()-t0)
    Path('runs/'+out+'.json').write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':replay(*sys.argv[1:])

