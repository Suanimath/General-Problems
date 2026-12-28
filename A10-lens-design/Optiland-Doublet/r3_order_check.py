"""Check all proposed convex substitutions with integer row determinants.
No Qhull, triangulation, rational linear solve or SVD is needed for this audit."""
from r3_glass import *
import math


def det(rows):
    M=[list(k)for k in rows];n=len(M);sgn=1;den=1
    for j in range(n-1):
        h=next((i for i in range(j,n) if M[i][j]),-1)
        if h<0:return 0
        if h!=j:
            M[h],M[j]=M[j],M[h];sgn*=-1
        a=M[j][j]
        for i in range(j+1,n):
            for k in range(j+1,n):
                v,r=divmod(a*M[i][k]-M[i][j]*M[j][k],den)
                assert r==0;M[i][k]=v
        den=a
    return sgn*M[-1][-1]


def row(g,code):
    F,d,C=map(Q,g)
    u=(F,d,C)if not code else ((F-C)/(d-1),(d-C)/(d-1),(d-F)/F,(d-C)/C)
    h=math.lcm(*[i.denominator for i in u])
    return [int(i*h)for i in u]+[h]


def run(tag='r3ordered'):
    t=time.monotonic();path=Path('runs/'+tag+'.npz');d=read(path.with_suffix('.json'))
    assert d['file']==hashlib.sha256(path.read_bytes()).hexdigest()
    a=np.load(path);n=len(unique);assert np.array_equal(a['unique'],unique)
    assert d['spectral_hash']==hashlib.sha256(G[unique].tobytes()).hexdigest()
    nm=[(Q(d)-1)/(Q(F)-Q(C))for F,d,C in G[unique]]
    order=sorted(range(n),key=nm.__getitem__)
    assert all(nm[i]<nm[j]for i,j in zip(order,order[1:])) and np.array_equal(order,a['order'])
    rank=np.argsort(order)
    L=[];R=[];counts={};checks=0
    for code in (0,5):
        rows=[row(g,code)for g in G[unique]]
        for pref in ('prefix','suffix'):
            k=pref+str(code)
            h=a[k];b=a[k+'_basis'];count=0
            assert b.shape==(n,len(rows[0]))
            for i,g in enumerate(b):
                if np.all(g==-1):
                    assert h[i]==(n if pref=='prefix' else -1)
                    continue
                assert i not in g and len(set(g))==len(g) and min(g)>=0 and max(g)<n
                if pref=='prefix':
                    assert max(rank[i],*rank[g])<=h[i]<n
                else:assert min(rank[i],*rank[g])>=h[i]>=0
                mat=[rows[v]for v in g]
                orient=det(mat);assert orient!=0
                for j in range(len(g)):
                    # All integer row scalings are positive.
                    num=det(mat[:j]+[rows[i]]+mat[j+1:])
                    assert num*orient>0
                    checks+=1
                count+=1
            counts[k]=count
            if pref=='prefix':L.append(h)
            else:R.append(h)
    P=catalog()[:n*(n-1)//2]
    index=np.full(len(G),-1,np.int32);index[unique]=np.arange(n)
    low,up=index[P].T
    assert np.all(rank[low]<rank[up])
    def gen(f,g):
        return (rank[up]-1<f[low])&(rank[low]+1>g[up])
    m=np.stack([gen(x,y)for x in L for y in R])
    idx=np.flatnonzero(np.any(m,axis=0))
    assert np.array_equal(a['ids'],idx)and np.array_equal(a['pairs'],P[idx])
    assert list(np.sum(m,axis=1))==[d[k]for k in ('raw','raw_color','color_raw','color')]
    assert len(idx)==d['joint']
    ws=read('runs/r3support.json');W=np.load('runs/r3support.npz')
    assert ws['hash']==hashlib.sha256(Path('runs/r3support.npz').read_bytes()).hexdigest()
    subset=(np.isin(P,W['selected'])).all(axis=1)
    assert subset.sum()==ws['pairs'] and np.all(np.isin(np.flatnonzero(subset),idx))
    report=dict(source=tag,file=d['file'],cases=counts,tests=checks,all_pairs=len(P),retained=len(idx),
        common=int(m.all(0).sum()),unrestricted_hull_pairs=int(subset.sum()),
        fraction=len(idx)/len(P),seconds=time.monotonic()-t)
    print(report)
    path.with_name(tag+'_proof.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

