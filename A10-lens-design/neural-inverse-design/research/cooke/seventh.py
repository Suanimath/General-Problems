"""C13. Exact elimination of ALL 12-node uniform disk rules of degree seven.

Unknowns are not presumed positive, y-paired, or lying on prescribed circles.
This is a rational certificate. No approximate polynomial roots or sign tests.
"""
from itertools import combinations
from time import perf_counter
import sympy as sp
from flint import ctx
from disk import disk
from common import BASE,Guard,read,save
from cubic_bound import must
from highrule import MomentSystem

def matrices(m,measure=disk):
    basis=[(i-j,j) for i in range(m+1) for j in range(i+1)]
    def mat(h,k):
        return sp.Matrix([[sp.Rational(str(measure(i+u+h,j+v+k))) for i,j in basis] for u,v in basis])
    return mat(0,0),mat(1,0),mat(0,1)

def check_lower():
    G,S,Y=matrices(3)
    J=G.inv()
    C=S*J*Y-Y*J*S
    must(G.det()>0 and C.rank()==4,'commutator rank')
    must(C[:6,:]==sp.zeros(6,10) and C[:,:6]==sp.zeros(10,6),'support of commutator')
    K=C[6:,6:].inv()
    P=sp.eye(5)[:4,:]; Q=sp.eye(5)[1:,:]
    F=(S*J)[6:,6:]*Q-(Y*J)[6:,6:]*P
    pairs=list(combinations(range(5),2))
    def skew(M):return [M[i,j]-M[j,i] for i,j in pairs]
    L=sp.Matrix([skew(A) for A in (P.T*K*P,Q.T*K*Q,P.T*K*Q,
                                  P.T*K*F,Q.T*K*F,P.T*J[6:,6:]*Q+F.T*K*F/2)])
    must(L.rank()==6,'six linear conditions')
    # Projective coordinates (a,b,c,t) are p13,p23,p24,p34 (indices from 0).
    a,b,c,t=sp.symbols('a b c t',real=True)
    sol=sp.linsolve((L,sp.zeros(6,1)),sp.symbols('p0:10'))
    must(sol!=sp.EmptySet,'linear kernel')
    N=sp.Matrix.hstack(*L.nullspace())
    sel=[pairs.index(k) for k in [(1,3),(2,3),(2,4),(3,4)]]
    N=N*N.extract(sel,range(4)).inv()
    must(L*N==sp.zeros(6,4) and N.rank()==4,'kernel parametrization')
    W=sp.zeros(5,5)
    for (i,j),p in zip(pairs,N*sp.Matrix([a,b,c,t])):
        W[i,j]=p;W[j,i]=-p
    pf=[sp.factor(W[i,j]*W[k,l]-W[i,k]*W[j,l]+W[i,l]*W[j,k]) for i,j,k,l in combinations(range(5),4)]
    needed=(245*a*a-60*b*b+118*b*t-894*t*t,1225*a*a-2520*a*c-5070*b*t-20413*t*t,
            14*a*c+51*b*t-16*t*t)
    for h,k in zip(needed,(0,2,4)):
        must(sp.cancel(h/pf[k]).is_Rational and sp.cancel(h/pf[k])!=0,'Pfaffian relation')
    must(118**2<4*60*894,'definite quadratic when a=0')
    # a=0 forces b=t=0. Every two-row minor of U then vanishes.
    must(W[:4,:4].subs({a:0,b:0,t:0})==sp.zeros(4,4),'excluded chart')
    # a != 0: choose a=1. Eliminate c and b*t by the last two relations.
    A,B,D=[p.subs(a,1) for p in needed]
    q=sp.expand(B+180*D)
    must(sp.expand(q-(1225+4110*b*t-23293*t*t))==0,'eliminate c')
    bt=(23293*t*t-1225)/4110
    csol=sp.expand((16*t*t-51*bt)/14)
    quart=121195764*t**4-23228450*t*t+300125
    rel=sp.cancel((245*t*t-60*bt**2+118*bt*t*t-894*t**4)/quart)
    must(rel.is_Rational and rel!=0,'quartic eliminant')
    bsol=20199294*t**3/167825-23839*t/1370
    must(sp.rem(sp.expand(t*bsol-bt),quart,t,domain=sp.QQ)==0,'polynomial form for b')
    chart=W.subs({a:1,b:bsol,c:csol})
    # The first and third columns here refer to coordinates 1 and 3, with p13=1.
    # Rows 1 and 3 of Z are the identity. This is an allowed change of basis.
    Z=sp.Matrix([[chart[k,3],chart[1,k]] for k in range(5)])
    def reduce_poly(v):
        return sp.factor(sp.rem(sp.expand(v),quart,t,domain=sp.QQ))
    for i,j in pairs:must(reduce_poly(Z[i,0]*Z[j,1]-Z[i,1]*Z[j,0]-chart[i,j])==0,'Pluecker lift')
    U,V,H=P*Z,Q*Z,F*Z
    M=U.T*K*V
    MS=U.T*K*H
    must(reduce_poly(M[0,1]-M[1,0])==0 and reduce_poly(MS[0,1]-MS[1,0])==0,'symmetry')
    # If real weights of either sign exist, the full Gram is congruent to diag(G,M).
    # The two positive principal minors below force all weights positive.
    delta=M-MS-U.T*((G-S).inv()[6:,6:])*U
    m11=reduce_poly(M[0,0]);det=reduce_poly(M.det());obstruction=reduce_poly(delta.det())
    must(m11==(21284818*t*t+4327925)/137 or sp.expand(137*m11-21284818*t*t-4327925)==0,'M11')
    must(sp.expand(137*det-198029670400*t*t-18167240000)==0,'det M')
    must(sp.expand(137*obstruction+10315080000*t*t+282240000)==0,'negative Schur determinant')
    return dict(det_G=str(G.det()),commutator=str(C[6:,6:]),kernel=str(N),
           pfaffians=list(map(str,pf)),quartic=str(quart),b=str(bsol),c=str(csol),
           leading=str(m11),det_M=str(det),det_Schur=str(obstruction),lower_bound=13,
           sympy=sp.__version__)

def main():
    out=BASE/'data/C13'
    guard=Guard(out)
    begin=perf_counter()
    proof=check_lower()
    u=read(BASE/'data/C07/cert/d07.json')['certificate']
    ctx.prec=u['precision']
    m=MomentSystem(u['d'],u['n'],u['k'],u['paired'])
    checked=m.certify(u['center'],u['active'],u['radius'])
    must(proof['lower_bound']==checked['rays'] and u['d']==7,'equality')
    save(out/'seventh.json',dict(**proof,upper=checked['rays'],contraction=checked['ratio'],
                                 elapsed_s=perf_counter()-begin))
    print(proof['det_Schur'],proof['lower_bound'],checked['rays'],checked['ratio'])
    guard.tick(1,1,True)
if __name__=='__main__':main()
