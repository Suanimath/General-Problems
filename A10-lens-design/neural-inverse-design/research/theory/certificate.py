"""A posteriori lower bound on the ratio of a restricted to the full common slope."""
from control import *
from itertools import combinations
def weights(A):
    points=[]
    for n in range(1,len(A)+1):
        for idx in combinations(range(len(A)),n):
            X=A[list(idx)]
            t=np.linalg.lstsq((X[1:]-X[0]).T,-X[0],rcond=1e-12)[0]
            l=np.zeros(len(A))
            l[list(idx)]=np.r_[1-t.sum(),t]
            if l.min()>=-1e-12:
                l=np.maximum(l,0)
                points.append(l/l.sum())
    return min(points,key=lambda x:np.linalg.norm(x@A))
def certify(G,w):
    A=np.column_stack((G[:,:8],G[:,8:]@w))
    l=weights(A)
    val=l@A
    slope=np.linalg.norm(val)
    upper=np.linalg.norm(l@G)
    primal=min(A@val)/slope if slope>0 else 0.
    assert abs(primal-slope)<1e-9
    return dict(lam=l.tolist(),primal=primal,upper=upper,ratio=primal/upper)
if __name__=='__main__':
    sets=[]
    for file in sorted(Path('T06').glob('???.json')):
        a=np.array(json.load(open(Path('../results/D05')/file.name))['1']['lens'])
        q=json.load(open(file))
        U=complement(a)
        w=U@(U.T@q['direction'])
        w/=np.linalg.norm(w)
        sets.append((file.name,U,q,np.outer(w,w)))
    results=[]
    for name,U,q,mat in sets:
        G=np.array(q['grad'])
        G/=np.linalg.norm(G,axis=1,keepdims=True)
        w=U.T@np.linalg.eigh(sum(z[-1] for z in sets)-mat)[1][:,-1]
        r=certify(G,w/np.linalg.norm(w))
        actual=json.load(open(Path('T07')/name))['approx']
        assert abs(r['primal']-actual)<1e-9
        assert r['upper']>=q['margin']-1e-10
        results.append(dict(seed=name[:3],actual=actual/q['margin'],**r))
    Path('T08.json').write_text(json.dumps(results,indent=2))
    for k in ('ratio','actual'):
        x=np.array([r[k] for r in results])
        print(k,np.quantile(x,[0,.5,1]),sum(x>=.95))
