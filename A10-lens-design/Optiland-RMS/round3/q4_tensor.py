"""Exact bivariate catalogue tables of a homogeneous quartic in 19 variables.
The first 18 entries are material-coordinate departures. The final coordinate is one.
"""
from q4_curv import *
from itertools import combinations_with_replacement as powers, permutations
import math
def gram_tensor(A):
    # A stores an optical response c + L d + sum(Kij di dj, i<=j).
    B=np.zeros((len(A),19,19))
    B[:,18,18]=A[:,0]
    B[:,18,:18]=A[:,1:19]*.5
    B[:,:18,18]=A[:,1:19]*.5
    B[:,tri[0],tri[1]]=A[:,19:]*.5
    B[:,tri[1],tri[0]]+=A[:,19:]*.5
    B=B.reshape(len(A),361)
    C=(B.T@B).reshape((19,)*4)
    return (C+C.transpose(0,2,1,3)+C.transpose(0,2,3,1))/3
def optical(u,alpha=0.,beta=0.,correction=0.,second=1.):
    K=u['W'][:23,tri[0],tri[1]].copy()
    K[:,tri[0]==tri[1]]*=.5
    A=np.column_stack([np.zeros(23),u['M'][:23],K*second])
    T=gram_tensor(u['Q'])+beta*gram_tensor(A)
    if correction:
        J=T[:18,:18,:18,18]
        C=((1.-correction)*J+correction*u['T']/24.)
        for i in range(4):
            s=[slice(18)]*4;s[i]=18
            T[tuple(s)]=C
    if alpha:
        for i in range(18):
            for idx in set(permutations((i,i,18,18))):T[idx]+=alpha/6
    assert np.max(abs(T-T.transpose(3,2,0,1)))<1.e-7
    return np.ascontiguousarray(T)
@lens.lru_cache(4)
def monom(deg=4):
    return [a for i in range(deg+1)for a in powers(range(3),i)]
def vandermonde(X):
    A=np.ones((len(X),35))
    for i,t in enumerate(monom()):
        for k in t:A[:,i]*=X[:,k]
    return A
@lens.lru_cache(32)
def index(j,k):
    types=[];positions=[];factors=[]
    for order in range(5):
        ids=[];mp=[];fac=[]
        for t,c in enumerate(monom()):
            for b,h0 in enumerate(monom()):
                if len(c)+len(h0)!=order:continue
                v=tuple(l+3*j for l in c)+tuple(l+3*k for l in h0)
                coeff=math.factorial(4)/math.factorial(4-order)
                for b0 in set(v):coeff/=math.factorial(v.count(b0))
                ids.append(v);mp.append((t,b));fac.append(coeff)
        types.append(tuple(np.array(ids).T));positions.append(tuple(np.array(mp).T));factors.append(np.array(fac))
    return types,positions,factors
def poly(T,v,j,k):
    c=np.r_[v,1.];c[3*j:3*j+3]=c[3*k:3*k+3]=0.
    ids,mp,f=index(j,k)
    S=np.zeros((35,35))
    Q=T
    for i in range(4,-1,-1):
        S[mp[i]]=Q[ids[i]]*f[i]
        if i:Q=Q@c
    return S
def evalpoly(T,U):
    V=np.c_[U,np.ones(len(U))]
    P=(V[:,:,None]*V[:,None,:]).reshape(len(U),-1)
    return ((P@T.reshape(361,361))*P).sum(1)
def table(A,S,B):
    # Only terms of bidegree (p,q) with p+q<=4 can occur.
    P=A[:,1:20]@S[1:20,1:20]@B[:,1:20].T
    P+=(A@S[:,0])[:,None]
    P+=(B[:,1:]@S[0,1:])[None,:]
    return P
def setup_domain(u,a,r=1.):
    h0=a['x'][25:].reshape(6,3)
    cand=[];D=[];V=[]
    for i in range(6):
        d=h[catalogue]-h0[i]
        dist=np.linalg.norm(d,axis=1)
        s=np.where(dist<=np.broadcast_to(r,(6,))[i]+1.e-9)[0]
        s=s[np.argsort(dist[s])]
        cand.append(catalogue[s]);D.append(d[s]);V.append(vandermonde(d[s]))
    return h0,cand,D,V
def test(tag='q4curv'):
    u=dict(np.load('models/'+tag+'.npz'))
    a=dict(np.load('models/'+str(u['anchor'])+'.npz'))
    T=optical(u)
    h0,cand,D,V=setup_domain(u,a,1.05)
    r=np.random.default_rng(3)
    Z=r.normal(size=(48,18))*.1
    terms0=terms(u,Z)
    score=terms0[:,[0,1,2,4,5]].sum(1)
    actual=evalpoly(T,Z)
    print('second-order residual cost vs analytic',np.max(abs(score-actual)))
    l=Z[0]
    tic=time.monotonic()
    size=0
    for j,k in itertools.combinations(range(6),2):
        S=poly(T,l,j,k)
        M=table(V[j],S,V[k])
        index0=(r.integers(len(V[j]),size=8),r.integers(len(V[k]),size=8))
        X=np.tile(l,(8,1))
        X[:,3*j:3*j+3]=D[j][index0[0]];X[:,3*k:3*k+3]=D[k][index0[1]]
        assert np.allclose(M[index0],evalpoly(T,X),rtol=1.e-10,atol=1.e-9)
        size+=M.size
    print('table',size,'sec',time.monotonic()-tic)
if __name__=='__main__':test(*sys.argv[1:])
