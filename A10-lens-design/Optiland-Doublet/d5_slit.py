"""Cut a homogeneous layer of a cemented doublet. A single reverse
adjoint evaluates the first variation of all invisible spherical cuts.
No independent per-colour or per-field detector is introduced.
"""
from d5_immerse import *
def dot(x,y):return (x*y).sum(-1)
def prod(x,y):return x[...,None]*y
def pz(n,p):return np.sqrt(n*n-dot(p,p))
def one(x,p,c,n,m,t):
    w=pz(n,p)
    h=w-c*dot(p,x)
    l=c*dot(x,x)/(h+np.sqrt(h*h-(c*n)**2*dot(x,x)))
    H=x+prod(l,p);z=l*w;N=1-c*z
    a=w*N-c*dot(H,p)
    K=(m*m-n*n)/(a+np.sqrt(a*a+m*m-n*n))
    q=p-prod(c*K,H)
    y=H+prod((t-z)/pz(m,q),q)
    return y,q,np.concatenate((H,z[...,None]),-1),K
def full(p,m):
    return np.concatenate([p,pz(m,p)[...,None]],-1)/np.asarray(m)[...,None]
def invert(P):
    return P*np.array([-1.,-1.,1.])
def parents(z,i):
    n,m=G[i,1]
    f=100.+z[8]
    c,l=z[:2]/100.
    t,u=z[3]*10.,z[5]*10.
    v=-(n-1.)*c
    H=1.+t*v/n
    w=v-(m-n)*l*H
    A=H+u*w/m
    d=(w+1./f)/((1.-m)*A)
    return n,m,f,c,l,d,t,u,v,H,w,A
def derivative(p,side,g,h):
    # derivative of c4 required to preserve EFL as gap index
    # eta is replaced by 1+(1-tau)(eta-1).
    n,m,f,c,l,d,t,u,v,H,w,A=p
    if side==0:
        a,b,eta,y,z,L,Q=h,l,n,H-g*v/n,v,H,u
    else:
        a,b,eta,y,z,L,Q=l,h,m,H,w,H+g*w/m,u-g
    de=eta-1.
    db=de*g*(a*y/eta+z/eta**2)
    dw=de*(a*y-b*L)-(m-eta)*b*db
    dA=db+Q*dw/m
    return (dw-(1.-m)*d*dA)/((1.-m)*A)
class Shell:
    def __init__(self,z,i,s,nr=5,ma=10):
        # s is the split form of a tangent or spherical front stop.
        assert s in (0,10)
        self.z=z;self.i=i;self.s=s;self.shape=p0=parents(z,i)
        n,m,f,c,l,b,t,u,v,H,w,A=p0
        q=nodes(nr,ma)
        d=q[:,2]>0
        q=q[d]
        W=q[:,2][None,None,:]*(2500./9.)
        p=np.sin(np.arange(3)*np.pi/120)
        p=np.stack([p*0.,p],-1)[:,None,None,:]
        y=6.25*q[:,0:2][None,None,:]
        if s==0:y=y-prod(c*dot(y,y)/(1.+np.sqrt(1-c*c*dot(y,y)))/pz(1.,p),p)
        a,j=G[i][:,None,:,None]
        y,p,_,_=one(y,p,c,1.,a,t)
        y,p,Y1,_=one(y,p,l,a,j,u)
        y,p,Y2,K=one(y,p,b,j,1.,A*f)
        slope=prod(1./pz(1.,p),p)
        def center(y):
            # nodes covers the semicircle x>=0. Its reflected half has
            # the opposite x and identical y. The full x centroid is zero.
            v=y.copy()
            v[...,1]-=np.einsum('akr,r->a',y[...,1],q[:,2])[:,None,None]/3.
            return v
        U=center(y);V=center(slope)
        df=-(W*dot(U,V)).sum()/(W*dot(V,V)).sum()
        X=y+df*slope;R=center(X)
        self.score=(W*dot(R,R)).sum();self.df=df;self.W=W
        self.sag_max=[np.max(np.linalg.norm(x[...,:2],axis=-1))for x in (Y1,Y2)]
        ep=1.e-23
        # Time-reversal construction Y_out held fixed, P_out varies as -R.
        p=-p+1j*ep*R
        y=X+prod((A*f+df)/pz(1.,p),p)
        y,p,R2,L=one(y,p,-b,1.,j,u)
        self.rear_response=2.*(W*(.5*L*dot(R2,R2)).imag).sum()/ep
        self.zlast=np.max(abs((R2.real*np.array([1.,1.,-1.]))-Y2))
        after=invert(full(p,j))
        _,p,R1,L=one(y,p,-l,j,a,t)
        before=invert(full(p,a))
        C=R1*np.array([1.,1.,-1.])
        self.zfirst=np.max(abs(C.real-Y1))
        self.C=C.real;self.dC=C.imag/ep
        self.dirs=(before.real,after.real)
        self.ddirs=(before.imag/ep,after.imag/ep)
        self.dispersion=(a-1.,j-1.)
    def width(self,side,g,c):
        # Common-coordinates cut at z0 + sign*g. The point and normal
        # depend on the cut. The adjoint Cdot,Ddot do not.
        s=2*side-1
        a=self.C-np.array([0.,0.,s*g]);v=self.dirs[side]
        B=a[...,2]-.5*c*dot(a,a);D=v[...,2]-c*dot(a,v)
        inc=D*D+2*c*B
        if np.min(inc)<1.e-11:raise ArithmeticError("cut misses real rays")
        normal=np.sqrt(inc)
        if c!=0. and np.any(D<=0.):
            step=(D-normal)/c
        else:step=-2*B/(D+normal)
        T=a+prod(step,v)
        N=np.array([0.,0.,1.])-c*T
        if np.min(N[...,2])<=0.:raise ArithmeticError('opposite cap')
        delta=dot(N,self.dC+prod(step,self.ddirs[side]))/normal
        optical=2*s*np.sum(self.W*self.dispersion[side]*delta)
        fix=derivative(self.shape,side,g,c)*self.rear_response
        return np.array([optical+fix,optical,fix,np.min(s*step),np.min(normal)])
def run(tag='d5_slit',key='r2bond15'):
    x,i,s0=load(key)
    s=slot(s0,0);assert s in (0,10)
    out=[]
    for n,m in [(3,6),(6,12),(16,32)]:
        a=Shell(x,i,s,n,m);checks=[]
        for side in range(2):
            for fac in [.01,.25,.6]:
                for k in [.0,.45,1.,1.15]:
                    g=fac*x[3+2*side]*10.;c=x[1]*k/100.
                    z=split(x,side,g,c)
                    try:
                        v=a.width(side,g,c)
                        def f(t):
                            r,_,d=point(z,i,s,side,t,n,m)
                            return np.array([r@r,d[3],d[21]])
                        h=.000003
                        diff=(f(-2*h)-8*f(-h)+8*f(h)-f(2*h))/(12*h)
                        ref0=f(0.)
                    except ArithmeticError:continue
                    q=np.array([v[0],derivative(a.shape,side,g,c)])
                    err=np.abs(q-diff[:2])
                    checks.append(dict(side=side,width=float(g),curvature=float(c),components=v.tolist(),
                        prediction=q.tolist(),difference=diff[:2].tolist(),error=err.tolist(),
                        score_disagreement=abs(a.score-ref0[0]),focus_disagreement=abs(a.df-ref0[2])))
        best=np.min([r['prediction'][0]for r in checks if r['components'][3]>0.])
        summary=dict(n=n,m=m,value=a.score,reverse_error=max(a.zfirst,a.zlast),best_derivative=float(best),
           score_error=max(r['score_disagreement']for r in checks),
           grad_error=np.max([r['error']for r in checks],0).tolist(),
           relative=np.max([np.array(r['error'])/(.01+np.abs(r['prediction']))for r in checks],0).tolist())
        print(n,m,len(checks),summary,flush=True)
        out.append(dict(summary=summary,checks=checks))
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
    assert max(t['summary']['score_error']for t in out)<1.e-9
    assert max(max(t['summary']['relative']) for t in out)<.0001
if __name__=='__main__':run(*sys.argv[1:])
