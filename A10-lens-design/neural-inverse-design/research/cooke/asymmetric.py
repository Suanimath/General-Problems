"""C19. Higher precision on the rim than on the disk."""
from joint_cert import A,ctx,sp,matrices,combinations,Guard,BASE,read,save,np,must,MomentSystem,error
from time import perf_counter
from math import comb
folder=BASE/'data/C19'

def rule_out(m,b):
    """If there are dim(P_m) interior and b boundary samples,
    the shifted matrices on interior evaluations must commute."""
    G,S,Y=matrices(m)
    jj=[j for i in range(m+1) for j in range(i+1)]
    n=len(jj)
    h=sp.symbols(f'h0:{b}')
    y=sp.Symbol('y')
    Q=sp.chebyshevt(b,y)
    r=list(h)
    for k in range(b,2*m+2):
        P=sp.Poly(sp.rem(y**k,Q,y,domain=sp.QQ),y)
        r.append(sum(P.nth(i)*v for i,v in enumerate(h)))
    U=sp.Matrix([[r[j+k] for j in jj]for k in jj])
    V=sp.Matrix([[r[j+k+1] for j in jj]for k in jj])
    M=(G-U)*(G-S).inv()*(Y-V)
    C=M-M.T
    idx=range(n-m-1,n)
    p=[sp.factor(C[i,j]) for i,j in combinations(idx,2)]
    gb=sp.groebner(p,*h,domain=sp.QQ,order="grevlex")
    must(list(gb)==[1],'nonempty equality locus')
    return dict(interior=n,boundary=b,lower=n+b+1,edge_equation=str(Q),
                equations=list(map(str,p)),basis=list(map(str,gb)))


class Rim(MomentSystem):
    def __init__(self,d,n,b):
        super().__init__(d,n+b,0,False)
        self.ni=n
        self.b=b
        self.y=[(A.pi()*(2*i+1)/(2*b)).cos() if 2*i+1!=b else A(0) for i in range(b)]
        self.cols=list(range(n))+list(range(self.n,self.n+n))+list(range(2*self.n,3*self.n))
        self.ndim=len(self.cols)
    def split(self,x):
        i=self.ni
        return x[:i]+[A(1)]*self.b,x[i:2*i]+self.y,x[2*i:]
    def __call__(self,x,active=None):
        return super().__call__(x,self.cols if active is None else [self.cols[i] for i in active])
    def feasible(self,x):
        s,y,w=self.split(x)
        must(all(0<p<1 for p in w),'weights')
        must(all(a<1 and a>v*v for a,v in zip(s[:self.ni],y)),'internal support')
        must(all(abs(v)<1 for v in self.y),'edge support')
    def real_grid(self,x):
        s,y,w=self.split([A(v) for v in x])
        s,y,w=map(lambda v:np.array(v,float),(s,y,w))
        return np.c_[np.sqrt(s-y*y),y,w]
    def upper(self,z):
        center,active=self.center(z['radial'][:self.ni]+z['y'][:self.ni]+z['weight'])
        u=self.certify(center,active)
        grid=np.c_[u['xyw'],np.zeros(u['rays'])]
        grid[-self.b:,3]=1./self.b
        y,p=grid[:,1],grid[:,3]
        e1=error(grid,self.d)[0]
        e2=max(abs(p@(y**j)-(0 if j%2 else comb(j,j//2)/2**j)) for j in range(2*self.b))
        must(max(e1,e2)<1.e-12,'numerical map')
        return dict(certificate=u,grid=grid,errors=[e1,e2],upper=len(grid),degree=[self.d,2*self.b-1])
def grid(d,b):
    return np.array(read(folder/f'cert/d{d}_{2*b-1}.json')['grid'],dtype=float)
def main():
    ctx.prec=576
    guard=Guard(folder/'cert')
    for i,(d,n,b) in enumerate([(5,6,4),(5,6,5),(7,11,5),(7,11,6),(9,17,6)]):
        t=perf_counter()
        z=read(folder/f'seeds/mj{d}_{n}_{b}.json')
        ret=Rim(d,n,b).upper(z)
        m=(d-1)//2
        ret['lower']=(m+1)*(m+2)//2+b
        if (d,b) in [(7,5),(9,6)]:
            ret['obstruction']=rule_out(m,b)
            ret['lower']=ret['obstruction']['lower']
        ret['elapsed_s']=perf_counter()-t
        must(ret['upper']>=ret['lower'],'upper vs lower')
        save(folder/f'cert/d{d}_{2*b-1}.json',ret)
        print(ret['degree'],ret['lower'],ret['upper'],ret['certificate']['ratio'],ret['errors'],
              round(ret['elapsed_s'],2),flush=True)
        guard.tick(i+1,5,True)
if __name__=='__main__':main()
