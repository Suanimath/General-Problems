"""C15. Sharp positive cubature counts for the four-ring pupil.
Inequalities are exact over the rationals. Floating nodes are export copies.
"""
from math import comb
import numpy as np
from flint import fmpq as Q,fmpq_mat as M,ctx
from scipy.linalg import eigh
from common import BASE,Guard,save,read
from discrete import empirical,gram
from cubic_bound import must
from highrule import MomentSystem,use
from quadrature import invariant
from disk import asfloat,nodes
from model import public_nodes
from time import perf_counter
RADIUS=[Q(4,25),Q(49,100),Q(81,100),Q(1)]
def ring_moments(index):
    """Each entry is an unnormalized moment of t=y^2 within a single ring."""
    m=index+2
    def mu(k):
        a=comb(2*k,k)+2*sum(comb(2*k,k-h*m) for h in range(1,k//m+1))
        return RADIUS[index]**k*(1+Q(m*a,4**k))
    return [mu(k) for k in range(8)]
def pencil(v):
    return M([[v[0],v[1]],[v[1],v[2]]]),M([[v[1],v[2]],[v[2],v[3]]])
def bound6(i):
    s=RADIUS[i]
    n,m,b,d=ring_moments(i)[:4]
    low=b*b/m
    high=s*b-(s*m-b)**2/(s*n-m)
    must(low<=d<=high,'sixth-moment inequalities')
    return low,d,high
def bound8(i):
    n,m,b,d,e=ring_moments(i)[:5]
    s=RADIUS[i]
    low=(M([[b,d]])*pencil([n,m,b,d])[0].inv()*M([[b],[d]]))[0,0]
    high=s*d-(s*b-d)**2/(s*m-b)
    must(low<=e<=high,'eighth-moment inequalities')
    return low,e,high
def positive2(A):
    must(A[0,0]>0 and A.det()>0,'positive matrix')
def five_rays(index,delta=Q(0)):
    z=ring_moments(index)
    z[4]+=delta
    G,S=pencil(z[1:5])
    # Quadrature of t times the desired positive measure.
    for mat in (G,S,G*RADIUS[index]-S):positive2(mat)
    r=z[0]-(M([[z[1],z[2]]])*S.inv()*M([[z[1]],[z[2]]]))[0,0]
    must(r>0,'positive central mass')
    return r
def conditional(i,count,delta=Q(0)):
    """Return double precision approximations only; existence follows separately."""
    s=asfloat(RADIUS[i])
    if count==i+3 and delta==0:
        x=public_nodes();return x[abs((x[:,:2]**2).sum(axis=1)-s)<1e-12]
    m=ring_moments(i)
    m[4]+=delta
    start=count%2
    G,S=pencil(m[start:4+start])
    cv=lambda z:np.array([[asfloat(t) for t in row] for row in z.tolist()])
    G=cv(G)
    v,V=eigh(cv(S),G)
    p=(G[0]@V)**2/(v if start else 1)
    data=[(s,a,b) for a,b in zip(v,p)]
    if start:data.append((s,0.,asfloat(m[0])-sum(p)))
    return nodes(data)

def degree3():
    G=gram(1);v=[(0,0),(1,0),(0,1)]
    def a(i,j):
        return M([[empirical(i+u+x,j+v0+y) for u,v0 in v] for x,y in v])
    # gram() orders the first three monomials as (1,s,y).
    S,Y=a(1,0),a(0,1)
    must(G==a(0,0) and (S*G.inv()*Y-Y*G.inv()*S).rank()==2,'rank lower bound 4')
    atoms=invariant(3)[1][::2]
    x=[u*u+v*v for u,v,w in atoms]+[v*v for u,v,w in atoms]+[w/9 for u,v,w in atoms]
    solver=MomentSystem(3,2,0,True,empirical)
    cen,active=solver.center(x)
    return solver.certify(cen,active)
def lower_and_upper():
    mu=[ring_moments(i) for i in range(4)]
    for j in range(6):
        for h in range(11-2*j):
            must(sum(m[j]*r**h for r,m in zip(RADIUS,mu))==18*empirical(h,2*j),'cosine sum')
    must([gram(k).rank() for k in range(4)]==[1,3,6,10],'low degrees')
    b=[bound6(i) for i in (1,2,3)]
    # Sixth errors must be (-a, 51a/19, -32a/19) for rings 2,3,4.
    must(b[0][1]==b[0][2],'second ring is upper extremal')
    s2,s3,s4=RADIUS[1:]
    gamma=(s4-s2)/(s4-s3)
    must(gamma==Q(51,19),'unique ratios')
    amax=(b[1][2]-b[1][1])/gamma
    must(0<amax<b[0][1]-b[0][0] and (gamma-1)*amax<b[2][1]-b[2][0] and b[1][1]>b[1][0],
         'all three exterior rings need four or more points')
    low3,e3,upper3=bound8(2);low4,e4,upper4=bound8(3)
    deficit=e3-low3
    must(0<deficit<upper4-e4 and low4<e4 and upper3==e3,'degree eight transfer')
    mass8=five_rays(3,deficit)
    mass9=five_rays(3)
    # All ring1,2,3 support points are forced by their indicated endpoint polynomials.
    for i in range(4):
        z=mu[i];n=i+3
        H=M([[z[(j+k)//2] if (j+k)%2==0 else Q(0) for j in range(n)] for k in range(n)])
        must(H.rank()==n,'univariate rank')
    return dict(amax=str(amax),bounds6=[[str(a) for a in row] for row in b],deficit=str(deficit),
            ring4_zero_mass8=str(mass8),ring4_zero_mass9=str(mass9)),deficit
def main():
    out=BASE/'data/C15'
    guard=Guard(out);ctx.prec=576
    t0=perf_counter()
    checks,deficit=lower_and_upper()
    c3=degree3();c4=use(out/'seed4.json',empirical)
    must(c3['rays']==4 and c4['rays']==6,'low-order upper bounds')
    u,v,w=[asfloat(empirical(i,j)) for i,j in ((1,0),(2,0),(0,2))]
    r=v/u;p=u*u/v
    grids={0:np.array([[0.,0.,1.]]),1:np.array([[np.sqrt(u),0.,1.]]),
           2:nodes([(0.,0.,1-p),(r,w/p,p)]),3:c3['xyw'],4:c4['xyw'],
           5:nodes(read(BASE/'data/C05/minimum.json')['upper']['orbits'])*[1,1,1/18],
           6:np.array(read(BASE/'data/C10/six.json')['certificate']['xyw'])}
    for d,counts in [(7,(3,4,4,4)),(8,(3,4,4,5)),(9,(3,4,5,5)),(10,(3,4,5,6))]:
        grids[d]=np.vstack([conditional(i,n,deficit if d==8 and i==3 else Q(0))
                            for i,n in enumerate(counts)])*[1.,1.,1/18]
    errors={}
    for d,z in grids.items():
        x,y,p=np.asarray(z).T
        s=x*x+y*y
        err=max(abs((p*s**i)@y**j-asfloat(empirical(i,j))) for i in range(d+1) for j in range(d+1-i))
        must(err<1.e-12 and min(p)>0 and max(s)<=1+2.e-15,'exported nodes')
        errors[d]=err
    print([(k,len(z)) for k,z in grids.items()],max(errors.values()),flush=True)
    save(out/'rings.json',dict(checks=checks,degree3=c3,degree4=c4,nodes=grids,float_errors=errors,
                                 seconds=perf_counter()-t0))
    guard.tick(1,1,True)
if __name__=='__main__':main()
