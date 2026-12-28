"""Give every alternative material pair the same number of starting points.

Use just the proven search cells. No spot measurements are consulted at
selection. Interior samples of the rectangular hull need not be feasible.
"""
from r3_glass import *
from hashlib import sha256
from scipy.stats import qmc


def coordinates(x):
    return np.column_stack((x[:,0],1./x[:,1],1./x[:,3],x[:,4]/x[:,3]))


def select(X,m,seed):
    # Order midpoints by farthest insertion in the four physical variables.
    y=.5*(X[:,:,0]+X[:,:,1])
    loc=np.arange(len(X))
    if len(X)<m:
        u=qmc.Sobol(5,scramble=True,seed=seed).random_base2((4*m-1).bit_length())
        j=np.arange(len(u))%len(X)
        z=X[j,:,0]+u*(X[j,:,1]-X[j,:,0])
        y=np.vstack((y,z));loc=np.r_[loc,j]
    A=coordinates(y);v=A.min(0);b=A.max(0)-v
    B=(A-v)/np.where(b>0.,b,1.)
    k=np.argmin(np.sum((B[:len(X)]-.5)**2,axis=1))
    d=np.full(len(B),np.inf)
    order=[]
    for j in range(m):
        assert d[k]>0.
        order.append(k)
        d=np.minimum(d,np.sum((B-B[k])**2,axis=1))
        k=np.argmax(d)
    u=loc[order];y=y[order]
    assert np.all(y>=X[u,:,0])and np.all(y<=X[u,:,1])
    assert len(np.unique(coordinates(y),axis=0))==m
    return u,y


def run(src='r3fixedset0_64',dst='r3diverse',quota='12'):
    q=int(quota);P=catalog();a=read('runs/'+src+'.json')
    path=Path('runs/'+src+'.npz')
    assert a['sha256']==sha256(path.read_bytes()).hexdigest()
    data=np.load(path)
    ids=data['ids'];X=data['boxes']
    assert len(X)==len(ids)==a['live'] and np.array_equal(P[ids],data['pairs']) and a['refid']not in ids
    groups=np.unique(ids)
    assert len(groups)==a['unresolved_pairs'] and np.isfinite(X).all()
    rows=[];loc=[];raw=[]
    for k in groups:
        ix=np.flatnonzero(ids==k)
        u,y=select(X[ix],q,int(35234+k))
        loc.append(ix[u]);raw.append(y)
        rows.append(dict(id=int(k),group=len(ix),distinct_source=len(np.unique(u)),quota=q,
                        glass=[names[i]for i in P[k]]))
    ind=np.concatenate(loc);A=np.concatenate(raw);box=np.repeat(A[:,:,None],2,axis=2)
    assert len(ind)==len(groups)*q and np.all(ids[ind]==np.repeat(groups,q))
    out=Path('runs/'+dst+'.npz')
    np.savez_compressed(out,ids=ids[ind],pairs=P[ids[ind]],boxes=box,source_index=ind)
    doc=dict(input=src,sha256=a['sha256'],stage=[a['first'],a['end'],a['stride']],cases=rows,
         groups=len(groups),quota=q,proposals=len(ind),file=sha256(out.read_bytes()).hexdigest())
    out.with_suffix('.json').write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
    print('selected',len(ind),'from',len(ids),'groups',len(groups),'used',len(np.unique(ind)))


def summarize(label='r3widefit'):
    doc=read('runs/'+label+'.json')
    selected=read('runs/'+doc['source']+'.json')
    locked=read('runs/'+label+'_locked.json')
    assert len(doc['results'])==len(locked)and doc['box_count']==selected['proposals']
    with np.load('runs/'+label+'.npz')as a:
        assert len(a['p'])==selected['proposals']
        assert np.array_equal(a['p'],catalog()[a['ids']])
        for r in selected['cases']:
            v=a['ids']==r['id']
            assert int(v.sum())==r['quota']
            for arm in ('fixed','free'):
                items=[k for k in locked if k['id']==r['id']and k['arm']==arm]
                good=v&(a[arm+'_constraint']<=0.)&np.isfinite(a[arm+'_rms'])
                assert len(items)==int(good.any())
                if good.any():
                    item=items[0];seed=item['seed']
                    assert good[seed]and a[arm+'_rms'][seed]==a[arm+'_rms'][good].min()
                    if item['validation']['eligible']:
                        assert abs(item['gpu_score']-item['validation']['score'])<1.e-8
    stats={}
    for key in ('fixed','free'):
        v=sorted((z for z in locked if z['arm']==key and z['validation']['eligible']),
                 key=lambda z:z['validation']['score'])
        stats[key]=dict(eligible=len(v),top=v[:8],max_delta=max(abs(z['validation']['delta'])for z in v))
        print(key,len(v),v[0]['glass'],v[0]['validation']['score'],stats[key]['max_delta'])
    Path('runs/'+label+'_summary.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if sys.argv[1:2]==['summary']:summarize(*sys.argv[2:])
    else:run(*sys.argv[1:])

