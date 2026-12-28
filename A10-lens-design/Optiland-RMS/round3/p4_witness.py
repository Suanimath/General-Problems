"""Exact check for the span of the four *stored* numerical modes.

All glass entries and eigenvector entries are read as binary rationals.
The certificate concerns this subspace and this catalogue. It does not
validate the analytic Hessian or rule out combinations with other modes.
"""
from p4_cone import *
from fractions import Fraction
from functools import reduce
import hashlib

def cross(a,b):
    return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def minus(a,b):return [x-y for x,y in zip(a,b)]
def binary(x):return Fraction.from_float(float(x))
def rational_solve(A,b):
    P=[list(x)+[binary(v)] for x,v in zip(zip(*A),b)]
    for j in range(len(P)):
        k=next(i for i in range(j,len(P))if P[i][j]!=0)
        P[j],P[k]=P[k],P[j]
        P[j]=[u/P[j][j] for u in P[j]]
        for i in range(len(P)):
            if i==j:continue
            P[i]=minus(P[i],[P[i][j]*v for v in P[j]])
    return [row[-1]for row in P]

def normals(I):
    # Use integer representation at a common power of two.
    den=max(float(v).as_integer_ratio()[1] for v in G[catalogue].ravel())
    scaled={int(t):[int(bin*den)for bin in G[t]]for t in catalogue}
    assert all([binary(v)*den for v in G[t]]==scaled[t]for t in catalogue)
    ch=ConvexHull(G[catalogue])
    out=[]
    for j,t in enumerate(I):
        origin=scaled[int(t)]
        for face in ch.simplices:
            idx=list(map(int,catalogue[face]))
            if int(t)not in idx:continue
            a,b=[minus(scaled[m],origin)for m in idx if m!=t]
            c=cross(a,b)
            if not any(c):continue
            divisor=reduce(math.gcd,c)
            c=[v//divisor for v in c]
            vs=[dot(c,minus(g,origin))for g in scaled.values()]
            if min(vs)>=0:c=[-u for u in c];vs=[-z for z in vs]
            assert max(vs)==0 and min(vs)<0
            out.append((j,c,idx))
    return out


def certify(tag):
    p=load_anchor('p4s')
    a=np.load('runs/'+tag+'_cone.npz')
    N=a['V'][:,:4];assert N.shape==(18,4) and a['lam'][3]<0<a['lam'][4]
    facets=normals(p['I'])
    H=[[dot(c,[binary(v)for v in vector])for vector in N[3*j:3*j+3].T] for j,c,_ in facets]
    F=np.array(H,float)
    F/=np.linalg.norm(F,axis=1)[:,None]
    certificates=[]
    for b in np.r_[np.eye(4),-np.eye(4)]:
        lam,err=nnls(F.T,b,maxiter=10000)
        ix=np.flatnonzero(lam>1.e-10)
        assert len(ix)==4
        M=[H[i]for i in ix]
        z=rational_solve(M,b)
        assert min(z)>0
        assert [dot(col,z)for col in zip(*M)]==list(map(binary,b))
        certificates.append(dict(sign=b.tolist(),rows=ix.tolist(),mu=[str(f)for f in z]))
    out=dict(catalogue_sha256=hashlib.sha256(G[catalogue].astype('<f8').tobytes()).hexdigest(),
             subspace_sha256=hashlib.sha256(N.astype('<f8').tobytes()).hexdigest(),faces=facets,
             modes=N.tolist(),proof=certificates,scope='Binary rational catalogue and the span of the four stored vectors only.')
    save('runs/'+tag+'_polar.json',out)
    print('active faces with exact supporting integer normals',len(facets),'signed axes',len(certificates),'all identities exact')
if __name__=='__main__':certify(sys.argv[1])

