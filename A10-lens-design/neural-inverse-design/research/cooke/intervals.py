"""Arb second-order forward jets for the ideal real-number prescription of 412.

No binary floats in the certified optics or proof. Numerical Newton steps generate
candidates only. Each call checks the forward sphere branch, incidence, transmission,
air spaces paraxially, and paraxial solves. There is no finite lens clear-aperture
restriction in the stated merit. This is NOT a certificate of manufacture.
"""
from flint import arb as A, arb_mat as M, ctx
import flint
import numpy as np
from common import Guard,BASE,read,save
from model import Model
from audit import fd
from upstream import make,residual,check
from time import perf_counter

N=5
idx=range(N)
ij=tuple((i,j) for i in idx for j in range(i+1))
Z=A(0)
O=A(1)
g0=(Z,)*N
H0=(Z,)*len(ij)

def need(v,why):
    if not v: raise ArithmeticError(why)
class J:
    __slots__=('a','g','H')
    def __init__(self,a,g=g0,H=H0): self.a,self.g,self.H=a,g,H
    @classmethod
    def unit(cls,v,i): return cls(v,tuple(O if i==k else Z for k in idx))
    def __neg__(self):
        return J(-self.a,[-a for a in self.g],[-a for a in self.H])
    def __add__(s,t):
        if type(t)!=J: return J(s.a+t,s.g,s.H)
        return J(s.a+t.a,[a+b for a,b in zip(s.g,t.g)],[a+b for a,b in zip(s.H,t.H)])
    __radd__=__add__
    def __sub__(s,t):
        if type(t)!=J: return J(s.a-t,s.g,s.H)
        return J(s.a-t.a,[a-b for a,b in zip(s.g,t.g)],[a-b for a,b in zip(s.H,t.H)])
    def __rsub__(s,t): return (-s)+t
    def __mul__(s,t):
        if type(t)!=J: return J(s.a*t,[a*t for a in s.g],[a*t for a in s.H])
        v,w=s.a,t.a
        u,z=s.g,t.g
        return J(v*w,[a*w+v*b for a,b in zip(u,z)],
                 [a*w+v*b+u[i]*z[j]+u[j]*z[i] for a,b,(i,j) in zip(s.H,t.H,ij)])
    __rmul__=__mul__
    def compose(s,v,d,dd):
        return J(v,[a*d for a in s.g],[a*d+dd*s.g[i]*s.g[j] for a,(i,j) in zip(s.H,ij)])
    def inv(s):
        need(0 not in s.a,'reciprocal at zero')
        b=O/s.a
        return s.compose(b,-b*b,2*b*b*b)
    def __truediv__(s,t): return s*t.inv() if type(t)==J else s*(O/t)
    def __rtruediv__(s,t): return s.inv()*t
    def sqrt(s):
        need(s.a>0,'nonpositive discriminant')
        b=s.a.sqrt()
        d=O/(2*b)
        return s.compose(b,d,-d/(2*s.a))
    def grad(s): return M([[t] for t in s.g])
    def hess(s):
        h=M(N,N)
        for a,(i,j) in zip(s.H,ij): h[i,j]=h[j,i]=a
        return h

class RealMerit:
    def __init__(self,branch_check=False):
        self.branch_check=branch_check
        self.f=A(50)
        self.rad=A(50)/9
        self.t=[A(4),A(5),A(3)/2,A(5),A(4)]
        self.nd=[A('1.62041'),A('1.62005'),A('1.62041')]
        self.vd=[A('60.32'),A('36.43'),A('60.32')]
        self.w=[O/(A(s)**2) for s in ('486.1327','587.5618','656.2725')]
        self.fields=[0,14,20]
        self.trig={k:(A.pi()*k/180).sin_cos() for k in self.fields}
        self.nodes=[]; self.axial=[]
        for r,num in zip(('0.4','0.7','0.9','1'),(3,4,5,6)):
            self.axial.append((A(r),Z,num))
            for k in range(num):
                x,y=(A.pi()*k/(num-1)).sin_cos()
                self.nodes.append((A(r)*x,A(r)*y,1))
    def indices(self,k):
        a=(self.w[k]-self.w[1])/(self.w[0]-self.w[2])
        n,m,p=[d+(d-1)*a/v for d,v in zip(self.nd,self.vd)]
        return [O,n,O,m,O,p,O]
    def __call__(self,x):
        self.margin=A(100000)
        self.min_gap=A(100000)
        c=[J.unit(v,i) for i,v in enumerate(x)]
        i0=self.indices(1)
        a,p=J(O),J(Z)
        for i in idx:
            p=p-a*c[i]*(i0[i+1]-i0[i])
            a=a+p*(self.t[i]/i0[i+1])
            if i==3: stop=(a-p*3)*self.rad
        need(stop.a>0 and a.a>0,'nonpositive stop or focus')
        c.append((p+O/self.f)/(a*(O-i0[5])))
        image=a*self.f
        def setup(k):
            ns=self.indices(k)
            a,b,p,q=J(O),J(Z),J(Z),J(O)
            for i in range(4):
                power=c[i]*(ns[i+1]-ns[i])
                p,q=p-power*a,q-power*b
                t=(self.t[i] if i!=3 else A(2))/ns[i+1]
                a,b=a+p*t,b+q*t
            need(a.a>0,'pupil branch')
            return ns,stop/a,b/a
        def trace(sett,h,x,y):
            ns,rad,z0=sett
            si,co=self.trig[h]
            X=rad*x
            Y=rad*y-z0*(si/co)
            u,v,w=J(Z),J(si),J(co)
            if self.branch_check:
                need(z0.a>0 or z0.a<0,'entrance plane sign')
                prev=(z0.a if z0.a<0 else Z)-(A('19.5')+image.a)/10
            for i in range(6):
                n2=ns[i]*ns[i]
                delta=ns[i+1]*ns[i+1]-n2
                b=w-c[i]*(X*u+Y*v)
                need(b.a>0,'incidence root')
                s=X*X+Y*Y
                D=b*b-c[i]*c[i]*n2*s
                r=D.sqrt()
                tau=c[i]*s/(b+r)
                H,K,T=X+tau*u,Y+tau*v,tau*w
                z=1-c[i]*T
                need(z.a>0,'opposite hemisphere')
                if self.branch_check:
                    # At the actual upstream origin, b_quadratic=-2*Bstart/n.
                    # A negative Bstart chooses the opposite root first. It
                    # must be on the far hemisphere to force the same result.
                    Bstart=b.a-c[i].a*n2*prev/w.a
                    far=w.a*(b.a+r.a)/n2-1
                    margin=max(Bstart.lower(),far.lower())
                    need(margin>0,'upstream branch ambiguity')
                    self.margin=min(self.margin,margin)
                    if i:
                        self.min_gap=min(self.min_gap,(T.a-prev).lower())
                    if i==3: # split the gap at the plane stop
                        self.min_gap=min(self.min_gap,(2-T.a).lower())
                        prev=A(-3)
                    elif i<5: prev=T.a-self.t[i]
                    else: self.min_gap=min(self.min_gap,(image.a-T.a).lower())
                mu=(r+(D+delta).sqrt()).inv()*delta
                u,v,w=u-mu*c[i]*H,v-mu*c[i]*K,w+mu*z
                need(w.a>0,'backward momentum')
                step=((image if i==5 else self.t[i])-T)/w
                X,Y=H+step*u,K+step*v
            return X,Y
        d=setup(1)
        chief={h:trace(d,h,Z,Z) for h in self.fields if h}
        chief[0]=(J(Z),J(Z))
        obj=J(Z)
        for k in range(3):
            sett=setup(k)
            for h in self.fields:
                dx,dy=chief[h]
                for u,v,m in (self.nodes if h else self.axial):
                    x,y=trace(sett,h,u,v)
                    x=x-dx; y=y-dy
                    obj=obj+(x*x+y*y)*m
        return obj*10000

def inf_norm(a):
    return max(sum(a[i,j].abs_upper() for j in range(a.ncols())).upper() for i in range(a.nrows()))
def positive(H):
    A0=M(H)
    for i in idx:
        d=A0[i,i]
        need(d>0,'LDL leading pivot')
        for j in range(i+1,N):
            for k in range(i+1,N):
                A0[j,k]=A0[j,k]-A0[j,i]*A0[i,k]/d

def show(x,d=24): return x.str(d,radius=True)
def middle(x,d=51): return x.mid().str(d,radius=False)
def certify(center,rad='1e-20',branch_check=False):
    """All entries in center and rad are decimal strings. This can be replayed
    independently of any numerical approximations used to find the center."""
    need(all(type(x)==str for x in center) and type(rad)==str,'decimal input')
    calc=RealMerit(branch_check)
    radius=A(rad)
    need(radius>0,'radius')
    box=[A(x,rad) for x in center]
    need(all(abs(x)<A('0.1') for x in box),'bounds')
    f=calc([A(x) for x in center])
    F=calc(box)
    G=f.grad(); H=f.hess()
    HF=F.hess()
    positive(HF)
    Y=H.inv()
    ident=M([[int(i==j) for j in idx] for i in idx])
    eta=inf_norm(Y*G)
    q=inf_norm(ident-Y*HF)
    ratio=q+eta/radius
    need(ratio<1,'contraction or inclusion')
    lam=(1-q)/inf_norm(Y)
    need(lam>0,'nonpositive lower bound')
    terr=(inf_norm(G)+inf_norm(HF)*radius/2)*radius*N
    value=f.a+A(0,terr.upper())
    need(value.is_finite(),'value')
    extra=(dict(branch_margin=show(calc.margin,15),min_dz=show(calc.min_gap,15)) if branch_check else {})
    return dict(**extra,center=center,radius=rad,f_enclosure=show(value,36),
                f_center=show(f.a,38),eta_upper=show(eta,10),q_upper=show(q,10),
                ratio_upper=show(ratio.upper(),10),lambda_lower=show(lam.lower(),12),
                positive_interval_ldl=True,prec=ctx.prec,flint=flint.__version__)
def grad(m,x):
    r,j=m.evaluate(x,True)
    if r is None: raise ArithmeticError('domain')
    return 2*j.T@r
def newton(m,x):
    a=grad(m,x); h=fd(lambda v:grad(m,v),x,1.e-7)
    H=(h+h.T)/2
    return np.linalg.solve(H,a),a,np.linalg.eigvalsh(H)
def make_center(x):
    calc=RealMerit()
    center=[A(str(v)) for v in x]
    for _ in range(2):
        f=calc(center)
        d=f.hess().solve(f.grad())
        center=[(v-d[i,0]).mid() for i,v in enumerate(center)]
    return [middle(v) for v in center]
def review(m,opt,c):
    t=perf_counter()
    source=np.array(c['x'])
    d,a,e=newton(m,source)
    row=dict(origin=c,grad=a,delta=d,eigenvalues=e,verified=False)
    y=source.copy()
    if e.min()>0 and max(abs(d))<1.e-3:
        try:
            for _ in range(10):
                step,_,_=newton(m,y)
                y-=step
                if max(abs(step))<2.e-14:break
            center=make_center(y)
            cert=certify(center)
            move=max(abs(A(x)-A(str(z))).abs_upper() for x,z in zip(center,source))
            nearby=bool(move+A(cert['radius'])<A('0.0001'))
            yy=np.array(center,dtype=float)
            r=residual(opt,yy)
            row.update(certificate=cert,verified=nearby,delta_infty=float(move),
                       external=float(r@r),cpp=m.phi(yy),geom=m.raw(yy)[1])
        except (ValueError,TypeError,ArithmeticError,ZeroDivisionError) as exc:
            row['error']=str(exc)
    if not row['verified']:
        # Exhibit a shorter distance point and check the direct real merit strictly drops.
        dx=-a/max(abs(a))*1.e-7
        y=source+dx
        calc=RealMerit()
        v,w=[calc([A(str(z)) for z in xx]) for xx in [source,y]]
        g=v.grad()
        slope=sum(g[i,0]*(A(str(y[i]))-A(str(source[i]))) for i in idx)
        r=residual(opt,y)
        row.update(probe=y,probe_external=r@r,probe_f=show(w.a),source_f=show(v.a),
                   slope=show(slope),proven_descent=bool(w.a<v.a and slope<0))
    row['seconds']=perf_counter()-t
    return row
def main():
    check()
    ctx.prec=224
    m=Model()
    opt=make()
    out=BASE/'data/C02'
    guard=Guard(out)
    clusters=[c for c in read(BASE/'data/C00/clusters.json') if not c['at_bound']]
    rows=[]
    for i,c in enumerate(clusters):
        path=out/f'cluster{i:02}.json'
        if not path.exists(): save(path,review(m,opt,c))
        r=read(path)
        rows.append(r)
        print(i,r['verified'],r.get('delta_infty'),r.get('error'),r.get('certificate',{}).get('f_enclosure'),r.get('proven_descent'),flush=True)
        guard.tick(i+1,len(clusters),True)
    save(out/'summary.json',dict(**guard.metadata,flint=flint.__version__,n=len(rows),
        verified=sum(r['verified'] for r in rows),certificates=sum('certificate' in r for r in rows),
        seconds=sum(r['seconds'] for r in rows)))
if __name__=='__main__': main()
