"""Nested convex envelopes of glass spectra, independent of any lens geometry."""
from r3_glass import *
from scipy.spatial import ConvexHull
from base import N,S


def features(code):
    F,d,C=G.T
    R=1./V;Z=(d-C)/(d-1.)
    # The matrix of the three central-colour power changes and the two
    # fractional drift changes is identical for all reduced-length seeds.
    if code==0:U=[F,d,C]
    elif code==1:U=[1./(d-1.),R,Z]
    elif code==2:U=[d,V,S]
    elif code==3:U=[1./d,R,Z]
    elif code==4:U=[1./(d-1.),R,Z,d/F-1.,d/C-1.]
    elif code==5:U=[R,Z,d/F-1.,d/C-1.]
    elif code==6:U=[1./(d-1.),R,Z,(d/F-1.)/R,(d/C-1.)/R]
    else:raise ValueError(code)
    # Conditioning only. Any invertible affine map preserves hull membership.
    X=np.stack(U,axis=1)[unique]
    X-=X.mean(0)
    Q,A,H=np.linalg.svd(X,full_matrices=False)
    assert A.min()>0
    return Q


def shells(code,n=6):
    a=features(code);m=np.arange(len(a));life=np.full(len(a),n+1,np.int32)
    for k in range(1,n+1):
        if len(m)<=a.shape[1]+1:
            life[m]=k
            break
        hull=ConvexHull(a[m])
        life[m[hull.vertices]]=k
        m=np.delete(m,hull.vertices)
    return life


def run(tag='r3hulls'):
    start=time.monotonic()
    scores=read('runs/r3phyE_rank.json')
    rows=scores['dense_feasible'][:20]
    U={names[k]:i for i,k in enumerate(unique)}
    idx=np.array([[U[t]for t in r['ids']] for r in rows]+[[U[names[t]]for t in load(k)[1]]
                 for k in ('r3split1','r3match6_w5','r3split0','r2flint01','r2finite')])
    data=[];table=[]
    for code in range(7):
        q=shells(code)
        h=q[idx]
        hist=np.bincount(q,minlength=8).tolist()
        print(code,hist,h[0],h[21],(h[:20].max(1)==1).sum(),(h[:20].max(1)<=3).sum())
        data.append(dict(code=code,histogram=hist,depths=h.tolist()))
        table.append(q)
    p=Path('runs/'+tag+'.npz')
    np.savez_compressed(p,unique=unique,layer=np.stack(table))
    doc=dict(seconds=time.monotonic()-start,methods=data,materials=len(unique),
       catalog=hashlib.sha256(G[unique].tobytes()).hexdigest(),pairs=[[names[i]for i in k]for k in unique[idx]],
       hash=hashlib.sha256(p.read_bytes()).hexdigest())
    p.with_suffix('.json').write_text(json.dumps(doc,indent=2)+'\n')


if __name__=='__main__':run()

