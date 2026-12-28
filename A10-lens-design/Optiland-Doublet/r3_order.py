"""An order-aware reduction for additive or separately concave support
problems on ordered glasses. Exact combination certificates; no optical
merit, identity of the reference or ray-trace results used during selection.
"""
from r3_support import *
from scipy.spatial import QhullError
from r3_hull_replay import lattice


def lifetime(order,X,rows):
    N=len(X);r=X.shape[1]
    limits=np.full(N,N,dtype=np.int32)
    support=np.full((N,r+1),-1,dtype=np.int32)
    active=np.empty(0,np.int32)
    count=0
    for k,q in enumerate(order):
        group=np.r_[active,q].astype(np.int32)
        active=group
        if len(group)<=r+1:continue
        try:outer=ConvexHull(X[group])
        except QhullError:continue
        use=group[outer.vertices]
        other=group[np.setdiff1d(np.arange(len(group)),outer.vertices)]
        if not len(other):continue
        try:mesh=Delaunay(X[use])
        except QhullError:continue
        cells=mesh.find_simplex(X[other],tol=1.e-9)
        keep=[]
        for y,b in zip(other,cells):
            if b<0:
                keep.append(y);continue
            ids=use[mesh.simplices[b]]
            mat=np.array([rows[i]+(Q(1),)for i in ids],dtype=object)
            target=rows[y]+(Q(1),)
            try:v=rational_solve(mat.T,target)
            except (StopIteration,ZeroDivisionError):
                keep.append(y);continue
            if min(v)<=0:
                keep.append(y);continue
            assert np.array_equal(np.asarray(v,object)@mat,np.array(target,object))
            assert y not in ids and limits[y]==N
            support[y]=ids
            limits[y]=k
            count+=1
        active=np.r_[use,np.asarray(keep,dtype=np.int32)]
    assert count+len(active)==N
    return limits,support


def run(tag='r3ordered'):
    t=time.monotonic();N=len(unique)
    X=np.argsort(V[unique])
    P=catalog()[:N*(N-1)//2]
    aux=dict(unique=unique,order=X.astype(np.int32))
    for code in [0,5]:
        a=features(code);R=spectra(code)
        for d,name in [(1,'prefix'),(-1,'suffix')]:
            length,support=lifetime(X[::d],a,R)
            bound=length if d==1 else N-1-length
            print(code,name,int((length<N).sum()),round(time.monotonic()-t,2))
            aux[name+str(code)]=bound
            aux[name+str(code)+'_basis']=support
    rank=np.argsort(X)
    i,j=np.triu_indices(N,1)
    i,j=np.minimum(i,j),np.maximum(i,j)
    p=np.where(rank[i]<rank[j],i,j)
    q=np.where(rank[i]<rank[j],j,i)
    assert np.array_equal(unique[p],P[:,0])and np.array_equal(unique[q],P[:,1])
    masks=[]
    for code in [0,5]:
        masks.append((rank[q]<=aux['prefix'+str(code)][p],rank[p]>=aux['suffix'+str(code)][q]))
    a,b=masks[0];c,d=masks[1]
    u=(a|c)&(b|d)
    ids=np.flatnonzero(u).astype(np.int32)
    assert np.array_equal(lattice(p,q),np.arange(len(P)))
    aux.update(ids=ids,pairs=P[ids])
    path=Path('runs/'+tag+'.npz')
    np.savez_compressed(path,**aux)
    info=dict(materials=N,ordered=len(P),raw=int((a&b).sum()),color=int((c&d).sum()),
         raw_color=int((a&d).sum()),color_raw=int((c&b).sum()),joint=int(u.sum()),
         adjacencies=int((u&(rank[q]==rank[p]+1)).sum()),
         seconds=time.monotonic()-t,file=hashlib.sha256(path.read_bytes()).hexdigest(),
         spectral_hash=hashlib.sha256(G[unique].tobytes()).hexdigest())
    assert info['adjacencies']==N-1
    print(info)
    path.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

