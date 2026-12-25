"""C16. Exact symbolic obstructions and interval certificates for JOINT.md."""
from itertools import combinations
from time import perf_counter
import sympy as sp
import numpy as np
from flint import arb as A,ctx
from seventh import matrices
from common import BASE,Guard,read,save
from highrule import MomentSystem
from disk import disk,nodes
from cubic_bound import must
from joint import closed,error
folder=BASE/'data/C16'

def equality_obstruction(m):
    """If there are dim(P_m) interior and m+1 boundary samples,
    the shifted matrices on interior evaluations must commute."""
    G,S,Y=matrices(m)
    jj=[j for i in range(m+1) for j in range(i+1)]
    n=len(jj)
    h=sp.symbols(f'h0:{m+1}')
    y=sp.Symbol('y')
    Q=sp.chebyshevt(m+1,y)
    r=list(h)
    for k in range(m+1,2*m+2):
        P=sp.Poly(sp.rem(y**k,Q,y,domain=sp.QQ),y)
        r.append(sum(P.nth(i)*v for i,v in enumerate(h)))
    U=sp.Matrix([[r[j+k] for j in jj]for k in jj])
    V=sp.Matrix([[r[j+k+1] for j in jj]for k in jj])
    M=(G-U)*(G-S).inv()*(Y-V)
    C=M-M.T
    idx=range(n-m-1,n)
    p=[sp.factor(C[i,j]) for i,j in combinations(idx,2)]
    gb=sp.groebner(p,*h,domain=sp.QQ)
    must(list(gb)==[1],'nonempty equality locus')
    return dict(interior=n,boundary=m+1,lower=n+m+2,edge_equation=str(Q),
                equations=list(map(str,p)),basis=list(map(str,gb)))

def verify_closed(d):
    # b_r = E[s^r] under the two beta masses, s^2 = (1+a)s-1/5-a/2.
    # v_r = area-weight moments of a single angular group incl. its rim, /c.
    # The recursion uses only Q(sqrt(17)), independently of nested roots.
    R=sp.Rational
    if d==3:
        groups=[(1,R(1,2),[R(1,k+1) for k in range(4)])]
        for k in range(4):
            must((R(1,6) if k==0 else 0)+R(2,3)/2**k+R(1,6)==R(1,k+1),'Simpson identity')
    elif d==5:
        a=(sp.sqrt(17)-1)/20
        groups=[]
        for c,h,u,rim in ((R(1,3),-2*a,0,(7-sp.sqrt(17))/72),
                          (R(2,3),a,R(3,4),(7-sp.sqrt(17))/144)):
            # The quadratic evaluated at 0, 1/2, 1 proves 0<s-<1/2<s+<1.
            p=R(1,5)+h/2
            must(bool(p>0) and bool(p-h>0),'interior and beta signs')
            b={-1:sp.radsimp((R(1,2)+h)/p),0:sp.S.One,1:R(1,2)}
            for k in (2,3):b[k]=sp.expand((1+h)*b[k-1]-p*b[k-2])
            w=[R(1,2)+b[-1]/6,R(1,2)]
            for k in range(1,5):w.append(sp.expand(w[-1]-b[k-1]/6))
            z=c*(R(1,2)-sp.radsimp((R(1,2)-h)/(p-h))/6)
            must(sp.expand(z-rim)==0 and bool(rim>0),'rim mass')
            groups.append((c,u,w))
    else:raise ValueError(d)
    for j in range(d//2+1):
        must(sp.expand(sum(c*u**j for c,u,w in groups)-sp.binomial(2*j,j)/4**j)==0,'rim moment')
        for i in range(d+1-2*j):
            val=sum(c*u**j*w[i+j] for c,u,w in groups)
            must(sp.expand(val-sp.Rational(str(disk(i,2*j))))==0,'area moment')
    n=(d+1)//2
    count=n*(n+1)//2+n
    must(len(closed(d))==count,'sharp lower bound')
    return dict(lower=count,upper=count,grid=closed(d),errors=error(closed(d),d),degree=d)

class Edge(MomentSystem):
    """Hold rim s,t exactly at the arcsine Gauss nodes (in Arb)."""
    def __init__(self,d,n,k):
        self.ni=n
        self.r=(d+1)//2
        if d==7:
            self.t=[(2+A(2).sqrt())/4,(2-A(2).sqrt())/4]
        elif d==9:
            self.t=[(5+A(5).sqrt())/8,(5-A(5).sqrt())/8,A(0)]
        else:raise ValueError(d)
        nh=len(self.t)
        super().__init__(d,n+nh,k,True)
        self.cols=[i for i in range(self.ndim) if not(n<=i<n+nh or
                              self.n+n-k<=i<2*self.n-k)]
        self.ndim=len(self.cols)
    def split(self,x):
        return (x[:self.ni]+[A(1)]*len(self.t),
                [A(0)]*self.k+x[self.ni:-self.n]+self.t,x[-self.n:])
    def __call__(self,x,active=None):
        return super().__call__(x,self.cols if active is None else [self.cols[i] for i in active])
    def feasible(self,x):
        s,t,w=self.split(x)
        must(all(0<v<1 for v in w),'positive mass')
        must(all(0<a<1 for a in s[:self.ni]),'s')
        must(all(0<v<a for v,a in zip(t[self.k:self.ni],s[self.k:self.ni])),'t')
    def real_grid(self,x):
        s,t,w=self.split([A(v) for v in x])
        return nodes([[float(a),float(b),float(c)] for a,b,c in zip(s,t,w)])
    def upper(self,z):
        center,active=self.center(z['radial'][:self.ni]+z['t'][self.k:self.ni]+z['weight'])
        u=self.certify(center,active)
        grid=np.c_[u['xyw'],np.zeros(u['rays'])]
        grid[-self.r:,3]=1./self.r
        return dict(certificate=u,grid=grid,errors=error(grid,self.d),upper=len(grid),degree=self.d)

def main():
    guard=Guard(folder)
    ctx.prec=576
    for i,d in enumerate((3,5,7,9)):
        t=perf_counter()
        if d<7:v=verify_closed(d)
        else:
            p=next((folder/'seeds').glob(f'r{d}-*.json'))
            z=read(p)
            v=Edge(d,z['n'],z['k']).upper(z)
            v['obstruction']=equality_obstruction((d-1)//2)
            v['lower']=v['obstruction']['lower']
            v['seed']=p.name
        v['elapsed_s']=perf_counter()-t
        must(max(v['errors'])<1.e-13 and v['lower']<=v['upper'],'numerics')
        save(folder/f'd{d:02}.json',v)
        print(d,v['lower'],v['upper'],v['errors'],round(v['elapsed_s'],4),flush=True)
        guard.tick(i+1,4,True)
if __name__=='__main__':main()
