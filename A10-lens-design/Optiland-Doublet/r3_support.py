"""Two exact convex hulls. Hull and triangulation algorithms only suggest
incidence; certificates use the exact rational values of the glass rows."""
from r3_hull import *
from r3_cert import rational_solve
from scipy.spatial import Delaunay
from math import lcm


def spectra(code):
    rows=[]
    for i in unique:
        a,b,c=map(Q,G[i])
        if code==0:row=(a,b,c)
        elif code==5:row=((a-c)/(b-1),(b-c)/(b-1),b/a-1,b/c-1)
        else:raise ValueError(code)
        rows.append(row)
    return rows


def integer(v):
    d=lcm(*[a.denominator for a in v])
    return [int(q*d)for q in v],d


def value(u,irow):
    a,b=irow
    return sum(x*y for x,y in zip(u,a)),b


def build(code):
    rows=spectra(code);X=np.array(rows,dtype=float)
    S=np.linalg.svd(X-X.mean(0),full_matrices=False)
    M=S.Vh.T/S.S[None,:]
    Y=(X-X.mean(0))@M
    obj=ConvexHull(Y);ids=np.sort(obj.vertices)
    assert np.array_equal(np.where(shells(code,1)==1)[0],ids)
    homogeneous=[integer(v)for v in rows]
    rays=[];gaps=[]
    # Exhibit a strictly exposing linear functional for each candidate
    # vertex. Its coefficients may come from any numerical construction.
    for i in ids:
        on=(obj.simplices==i).any(axis=1)
        d=M@np.sum(obj.equations[on,:-1],axis=0)
        u,_=integer(list(map(Q,d)))
        a,b=value(u,homogeneous[i])
        gaps0=[]
        for j,r in enumerate(homogeneous):
            if i==j:continue
            x,y=value(u,r)
            assert a*y>x*b,(code,i,j)
            gaps0.append((a*y-x*b)/(b*y))
        rays.append(u)
        gaps.append(min(gaps0)/np.linalg.norm(np.array(u,dtype=float)))
    interior=np.setdiff1d(np.arange(len(rows)),ids)
    mesh=Delaunay(Y[ids])
    cells=mesh.find_simplex(Y[interior],tol=1.e-9)
    assert np.min(cells)>=0
    cover=np.full((len(rows),len(rows[0])+1),-1,np.int32)
    min_contact=Q(1)
    for i,cell in zip(interior,cells):
        J=ids[mesh.simplices[cell]]
        A=[list(rows[j])+[Q(1)] for j in J]
        y=list(rows[i])+[Q(1)]
        v=rational_solve(list(zip(*A)),y)
        assert min(v)>=0 and sum(v)==1 and all(type(a)==Q for a in v)
        min_contact=min(min_contact,min(v))
        for j,w in enumerate(y):
            assert sum(v[k]*r[j]for k,r in enumerate(A))==w
        cover[i]=J
    print('hull',code,len(ids),min(gaps),float(min_contact))
    return ids,cover,dict(mode=code,vertex_ids=ids.tolist(),directions=rays,
        minimum_normalized_gap=min(gaps),minimum_weight=float(min_contact))


def run(tag='r3support'):
    t=time.monotonic()
    u,c,e=build(0);v,d,f=build(5)
    sel=np.union1d(u,v)
    # A positive projective change from raw spectra into transported
    # normalised powers preserves all lines and faces of the hull.
    Y=spectra(0)
    for a,b,h in Y:
        p,r,s=1/(b-1),(a-h)/(b-1),(b-h)/(b-1)
        assert (1+(1-s+r)/p,1+1/p,1+(1-s)/p)==(a,b,h)
    pair=unique[sel]
    path=Path('runs/'+tag+'.npz')
    np.savez_compressed(path,raw=c,dispersion=d,selected=pair,unique=unique)
    doc=dict(raw=e,dispersion=f,selected=len(pair),overlap=len(np.intersect1d(u,v)),total=len(Y),
             pairs=len(pair)*(len(pair)-1)//2,labels=[names[k]for k in pair],
             spectral_hash=hashlib.sha256(G[unique].tobytes()).hexdigest(),
             hash=hashlib.sha256(path.read_bytes()).hexdigest(),seconds=time.monotonic()-t)
    print('union',len(pair),'pairs',doc['pairs'],'elapsed',doc['seconds'])
    path.with_suffix('.json').write_text(json.dumps(doc,indent=2)+'\n')


if __name__=='__main__':run()

