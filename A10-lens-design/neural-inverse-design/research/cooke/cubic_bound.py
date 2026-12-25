"""C05a: rigorous weighted-moment lower bound, and existence via interval contraction.

See THEORY.md for the algebraic derivation including signed and asymmetric rules.
This module uses no optical solver, no numerical eigensolver, and no fitted lenses.
"""
from flint import fmpq as Q, fmpq_mat as M, arb as A, arb_mat as R, ctx
from common import save,BASE,Guard
from time import perf_counter

def must(condition,tag):
    if not condition:raise ArithmeticError(tag)
def moment(i,j):
    """Sum s**i y**j of the 18 unit-pupil rays, exact for i+j <= 5."""
    must(0<=i and 0<=j and i+j<=5,'moment index')
    if j%2:return Q(0)
    l=j//2
    result=Q(0)
    for n,s in enumerate((Q(4,25),Q(49,100),Q(81,100),Q(1)),3):
        angular=(Q(n),Q(n+1,2),1+Q(3*(n-1),8)+Q(int(n==3),4))[l]
        result+=s**(i+l)*angular
    return result

basis=((0,0),(1,0),(0,1),(2,0),(1,1),(0,2))
def gram(h,k,mu=moment):
    return M([[mu(i+u+h,j+v+k) for i,j in basis] for u,v in basis])
def vec(a,b,c):
    return M([[h] for h in [0,0,0,a,b,c]])
def entry(z):
    return z[0,0]
def lower(mu=moment):
    G,S,Y=gram(0,0,mu),gram(1,0,mu),gram(0,1,mu)
    J=G.inv()
    C=S*J*Y-Y*J*S
    k,l=C[3,4],C[4,5]
    must(G.det()>0 and k>0 and l>0 and C.rank()==2,'rank and commutator')
    must(all(not C[i,j] for i in range(6) for j in range(6)
             if (i,j) not in ((3,4),(4,3),(4,5),(5,4))),'parity block')
    r=-l/k
    za,zb,z=vec(1,0,r),vec(0,1,0),vec(l,0,k)
    f=S*J*za-Y*J*zb
    g=r*S*J*zb-Y*J*za
    coef=entry(z.transpose()*f)
    must(coef!=0 and entry(z.transpose()*g)==0,'B forced to zero')
    A2=-k/r
    a=g[4,0]/r
    schur=1-a-A2*entry(za.transpose()*(G-S).inv()*za)
    must(A2>0 and r<0 and schur<0,'seven nodes are impossible on s<=1')
    return {n:dict(rational=str(x),approx=float(x.numerator)/float(x.denominator))
            for n,x in [('det_G',G.det()),('k',k),('l',l),('r',r),('coef',coef),
                       ('A_squared',A2),('a',a),('Schur',schur)]}

orders=[(i,j) for j in (0,1,2) for i in range(6-2*j)]
def expand(x):
    # Four unknown radii squared and the rim s=1, three nonzero t=y^2, five weights.
    s=[x[0],A(1),*x[1:4]]
    t=[A(0),A(0),*x[4:7]]
    p=x[7:12]
    return s,t,p

def equations(x,mu=moment):
    s,t,p=expand(x)
    F=[];D=[]
    for i,j in orders:
        def term(k,m,n):
            return (s[k]**m if m else A(1))*(t[k]**n if n else A(1))
        row=[term(k,i,j) for k in range(5)]
        F.append([sum(row[k]*p[k] for k in range(5))-A(mu(i,2*j))])
        ds=[i*p[k]*term(k,i-1,j) if i else A(0) for k in [0,2,3,4]]
        dt=[j*p[k]*term(k,i,j-1) if j else A(0) for k in [2,3,4]]
        D.append(ds+dt+row)
    return R(F),R(D)
def start():
    # Approximate seed found by bounded least squares on the pupil alone.
    v=['0.68068229','0.17789135','0.57849573','0.96595926']
    t=['0.22365133','0.7754744','0.63681419']
    w=['0.11955821','0.10713023','0.19727615','0.22230325','0.35373216']
    return [A(a) for a in v]+[A(a)*(1+A(b))/2 for a,b in zip(v[1:],t)]+[A(a)*18 for a in w]
def approx():
    x=start()
    for it in range(7):
        F,H=equations(x)
        d=H.solve(F)
        x=[(a-d[i,0]).mid() for i,a in enumerate(x)]
    return [a.str(65,radius=False) for a in x]

def norm(a):
    return max(sum(a[i,j].abs_upper() for j in range(a.ncols())).upper() for i in range(a.nrows()))
def upper(center,rad='1e-32',mu=moment):
    radius=A(rad)
    must(len(center)==12 and radius>0,'radius and center')
    box=[A(a,rad) for a in center]
    s,t,p=expand(box)
    must(all(a>0 and a<=1 for a in s),'radial range')
    must(all(b>0 and b<a for a,b in zip(s[2:],t[2:])),'angular range')
    must(all(a>0 for a in p),'positive weights')
    F,H=equations([A(a) for a in center],mu)
    K=H.inv()
    I=R([[int(i==j) for j in range(12)] for i in range(12)])
    DF=equations(box,mu)[1]
    eta=norm(K*F)
    q=norm(I-K*DF)
    must(eta/radius+q<1,'interval contraction')
    return dict(center=center,rad=rad,q=q.str(13),eta=eta.str(13),ratio=(q+eta/radius).str(13),
                precision_bits=ctx.prec,orbits=[[float(u),float(v),float(w)] for u,v,w in zip(s,t,p)])
def main():
    ctx.prec=288
    folder=BASE/'data/C05'
    guard=Guard(folder)
    t=perf_counter()
    lo=lower();hi=upper(approx())
    print({k:round(v['approx'],6) for k,v in lo.items()})
    print(hi['orbits'],hi['ratio'])
    save(folder/'minimum.json',dict(lower=lo,upper=hi,seconds=perf_counter()-t))
    guard.tick(1,1,True)
if __name__=='__main__':main()
