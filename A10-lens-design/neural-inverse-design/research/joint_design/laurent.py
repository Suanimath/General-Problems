"""J12. Four refractions, two isotransfer bends, Laurent aberration vectors.

The variable u is positive in every tested branch. The optical coefficients
in homogeneous entrance coordinates have powers from -4 to 4 for geometry
and -2 to 2 for first-order color. Use a scaled Chebyshev interval to avoid
subtracting very large powers of mm in the interpolation.
"""
from bending import *
from numpy.polynomial import chebyshev as ch
from numpy.polynomial import polynomial as pol
from math import comb
import heapq

def quad(x):
    a,b=x.T
    return np.column_stack([a*a,2*a*b,b*b])

def coefficients(Z):
    """Batch output rows. First 6 geometric basis terms, 2 F and 2 C."""
    Z=np.asarray(Z).reshape(-1,37)
    k=len(Z)
    dtype=Z.dtype
    c=np.zeros((k,11),dtype=dtype);c[:,CURVED]=Z[:,:8]*.01
    N=np.ones((k,11,3),dtype=dtype)
    N[:,MEDIA]=Z[:,19:].reshape(k,3,6).transpose(0,2,1)
    diff=N-np.concatenate([np.ones((k,1,3)),N[:,:-1]],axis=1)
    tau=Z[:,8:19]/N[:,:,0]
    phi=c*diff[:,:,0]
    q=np.array([[1.,0.]]*k);p=np.array([[0.,1.]]*k)
    history=[]
    for j in range(11):
        w=p-phi[:,j,None]*q
        history.append((q,p,w))
        q,p=q+tau[:,j,None]*w,w
    A,B=q.T
    geom=np.zeros((k,3,2),dtype=dtype)
    chrom=np.zeros((k,2,2),dtype=dtype)
    for j,(q,p,w) in enumerate(history):
        # Image height immediately after the refraction expressed in that plane.
        a=A*w[:,1]-B*w[:,0]
        b=B*q[:,0]-A*q[:,1]
        m=N[:,j,0];n=m-diff[:,j,0]
        k0=c[:,j];t=tau[:,j];f=phi[:,j]
        v=p+(n*k0)[:,None]*q
        term1=(a*f/(2.*n*m))[:,None]*v-(b*f*k0/(2.*n))[:,None]*p
        term2=-(b*f/(2.*n*m))[:,None]*q
        term3=(a*t/(2.*m*m))[:,None]*w
        geom+=(quad(q)[:,:,None]*term1[:,None,:]+quad(v)[:,:,None]*term2[:,None,:]+
               quad(w)[:,:,None]*term3[:,None,:])
        h1=-(b*k0)[:,None]*(diff[:,j,1:]-diff[:,j,0:1])
        h2=-(a*t/m)[:,None]*(N[:,j,1:]-N[:,j,0:1])
        chrom+=h1[:,:,None]*q[:,None,:]+h2[:,:,None]*w[:,None,:]
    return np.column_stack((geom.reshape(len(Z),6),chrom.reshape(len(Z),4)))

def optical_basis(z,e,beta=1.):
    """Linear image of ten simple monomials. The allowed differences span at most nine."""
    vals=e.main[:e.nbase+e.ncolor]
    mats=abcd(z[:25])
    f=-1./mats[-1,1,0]
    ep=mats[9,0,1]/mats[9,0,0]
    q=vals[:,:2]*abs(f)/e.spec[1]/2.;q[:,1]-=vals[:,4]*ep
    p=np.column_stack((np.zeros(len(q)),vals[:,2]))
    norm=lambda x,y:np.sum(x*y,axis=1)
    D=np.stack([norm(q,q),norm(q,p),norm(p,p)],axis=1)
    H=np.stack([q,p],axis=2)
    a=np.zeros((3,len(p),2,10))
    a[:,:,:,:6]=(D[:,None,:,None]*H[:,:,None,:]).reshape(-1,2,6)
    a[1,:,:,6:8]=H;a[2,:,:,8:10]=H
    k=e.nbase
    if e.full_d:
        d=e.primary.residual(np.concatenate([np.zeros((k,2,1)),a[0,:k]],axis=2))[:,1:]
    else:d=a[0,:2,1]*np.sqrt(2.)
    r=e.color_terms(a[:,k:])
    return np.vstack([d,np.sqrt(beta)*r,np.zeros((10,10))])

C9=np.cos(np.pi*(np.arange(9)+.5)/9)
V9=ch.chebvander(C9,8)
R9=np.linalg.inv(V9)
class Curve:
    def __init__(self,bend):
        self.b=bend
        lo,hi=bend.u_bounds
        self.mid=(hi+lo)/2.;self.rad=(hi-lo)/2.
        require(bend.regular_only and self.mid!=0.,'pole in interpolation range')
        self.k=self.rad/self.mid
        vals=np.vstack([bend.at(self.actual(x)) for x in C9])
        self.coef=R9@(coefficients(vals)*(1.+self.k*C9[:,None])**4)

    def actual(self,x):return x*self.rad+self.mid
    def relative(self,u):return (u-self.mid)/self.rad
    def interval(self,s):
        return self.relative(s.low),self.relative(s.high)
    def vector(self,x):
        return ch.chebval(x,self.coef)/(1.+self.k*x)**4
    def numerator(self,origin,basis):
        """Numerator of basis @ coeff(u) + origin, in Chebyshev coordinates."""
        a=self.coef@basis.T
        h=ch.chebpow(np.array([1.,self.k]),4)
        a[:len(h)]+=h[:,None]*origin[None,:]
        return a
def norm_poly(c):
    G=c@c.T
    N=len(c)
    a,b=np.indices((N,N))
    return .5*(np.bincount((a+b).ravel(),weights=G.ravel(),minlength=2*N-1)+
                np.bincount(np.abs(a-b).ravel(),weights=G.ravel(),minlength=2*N-1))
def best_along(s,interval,origin,basis):
    a,b=s.interval(interval)
    num=s.numerator(origin,basis)
    v=norm_poly(num)
    stationary=ch.chebsub(ch.chebmul(ch.chebder(v),[1.,s.k]),8*s.k*v)
    roots=ch.chebroots(stationary)
    ok=(abs(roots.imag)<1.e-7)&(roots.real>=a)&(roots.real<=b)
    options=np.r_[a,b,roots.real[ok]]
    scores=np.array([np.linalg.norm(origin+basis@s.vector(t))**2 for t in options])
    j=np.argmin(scores)
    return options[j],scores[j],options

class Product:
    """Hold each d half fixed. All structural coordinates are searched jointly."""
    def __init__(self,z,e=None,beta=1.,ridge=None,cache=None):
        self.z=z
        self.e=color_rule() if e is None else e
        self.s=[Curve(Bend(z,i)) for i in (0,1)]
        R,J,_=cache if cache is not None else self.e.evaluate(z,ridge is not None,beta)
        self.base=coefficients(z)[0]
        W=optical_basis(z,self.e,beta)
        # Geometry feasibility is screened later on the true trace.
        R=R.copy();R[-10:]=0.
        A=np.column_stack((R,W))
        if ridge is not None:
            B=J[:,:19].copy();B[-10:]=0.
            Q,_=np.linalg.qr(np.vstack([B,np.diag(ridge/geom_scale(z))]),mode='reduced')
            A=np.vstack((A,np.zeros((19,A.shape[1]))))
            A-=Q@(Q.T@A)
        _,Y=np.linalg.qr(A,mode='reduced')
        self.W=Y[:,1:];self.R=Y[:,0]-2.*self.W@self.base
    def coefficients(self,t):
        return sum(s.vector(u) for s,u in zip(self.s,t))-self.base
    def surrogate(self,t):
        a=self.R+self.W@(self.coefficients(t)+self.base)
        return a@a
    def at(self,t):
        y=self.z.copy()
        for s,v in zip(self.s,t):y[s.b.slice]=s.b.curved(s.actual(v))
        return y
    def minimize(self,branches,count=5,init=None):
        t=[.5*sum(s.interval(v)) for s,v in zip(self.s,branches)] if init is None else list(init)
        for _ in range(count):
            prev=t.copy()
            for i in (0,1):
                z=self.R+self.W@self.s[1-i].vector(t[1-i])
                t[i]=best_along(self.s[i],branches[i],z,self.W)[0]
            if max(abs(a-b) for a,b in zip(prev,t))<1.e-10:break
        return np.array(t),self.surrogate(t)
    def all(self,count=5):
        items=[]
        for v in product(*(s.b.intervals() for s in self.s)):
            t,objective=self.minimize(v,count)
            items.append(dict(signs=''.join(s.signs for s in v),t=t,predicted=objective,z=self.at(t)))
        return sorted(items,key=lambda a:a['predicted'])
def verify():
    root=DATA/'J12';guard=Guard(root)
    records=[]
    source=read(DATA/'J11/branches.json')
    for j in [0,1,4,8]:
        z=np.array(source[j]['z'])
        e=color_rule()
        p=Product(z,e)
        c=coefficients(z)[0]
        phi=optical_basis(z,e)
        b=Cubic(z,e)
        dl=[];L=[]
        for i in range(6):
            point=model().index[7::67]
            y=[z.copy() for a in point]
            for a,w in zip(y,point):
                new=triples(z).copy();new[i]=w
                a[:]=new_state(z,new,False)
            err=(coefficients(y)-c)@phi.T-b.residual(i,point).T
            L.append(np.max(abs(err)))
        t=np.array(list(product(np.linspace(-1.,1.,13),repeat=2)))
        Y=np.array([p.at(v) for v in t])
        u=coefficients(Y)
        interp=np.array([p.coefficients(v) for v in t])
        defect=np.max(abs((u-interp)@phi.T))
        rank=np.linalg.svd((u-c)@phi.T,compute_uv=False)
        best=p.all(4)
        result=dict(case=j,reference=z,interpolation_abs=defect,switch_match=max(L),spectrum=rank[:12],branches=best)
        records.append(result)
        print(j,len(best),best[0]['signs'],defect,max(L),rank[[8,9]],flush=True)
        save(root/'curves.json',records)
        require(max(defect,max(L))<1.e-8 and rank[9]<1.e-8,'Laurent identity')
        guard.tick(len(records),4)
if __name__=='__main__':verify()

