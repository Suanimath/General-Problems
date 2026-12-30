"""Second-order directed real-ray check of the F-C homotopy.

Differentiate the unconstrained shared-detector profile by its Schur
complement. This implementation centers the ray positions directly,
independently of the zeroth-order dual certificate in d5gc_raybound.
"""
from d5gc_raybound import *
class D2:
    def __init__(self,z,d=0.,dd=0.):
        self.i=box(z);self.d=box(d);self.h=box(dd)
    def __add__(self,v):
        v=lift(v);return D2(self.i+v.i,self.d+v.d,self.h+v.h)
    __radd__=__add__
    def __neg__(self):return D2(-self.i,-self.d,-self.h)
    def __sub__(self,v):return self+(-lift(v))
    def __rsub__(self,v):return lift(v)+(-self)
    def __mul__(self,v):
        v=lift(v)
        return D2(self.i*v.i,self.d*v.i+self.i*v.d,self.h*v.i+2.*self.d*v.d+self.i*v.h)
    __rmul__=__mul__
    def square(self):
        return D2(self.i.square(),2.*self.i*self.d,2.*(self.d.square()+self.i*self.h))
    def reciprocal(self):
        v=self.i.reciprocal();d=-self.d*v.square()
        return D2(v,d,(2.*self.d.square()*v-self.h)*v.square())
    def __truediv__(self,v):return self*lift(v).reciprocal()
    def __rtruediv__(self,v):return self.reciprocal()*lift(v)
    def root(self):
        v=self.i.root();d=self.d/(2.*v)
        return D2(v,d,(self.h-2.*d.square())/(2.*v))
def lift(v):return v if isinstance(v,D2)else D2(v)
def geometry(data,l,r):
    (a,b),p=data.root(l);(c,d),q=data.root(r)
    x=Interval(p.l,q.h);y=rational_span(c,b)
    v=lambda t:polynomial_interval(t,c,b,l,r)
    # R(Y,s)=0. E=E(Y) is affine and D(Y,s) is affine in s.
    Ry=v(data.Ry);yd=-v(data.Rs)/Ry
    yh=-(v(data.Ry.partial(0))*yd.square()+2.*v(data.Ry.partial(1))*yd+v(data.Rs.partial(1)))/Ry
    xd=v(data.xp)/v(data.den);ey=v(data.E.partial(0));dy=v(data.D.partial(0))
    assert not data.E.partial(0).partial(0).a and not data.E.partial(1).a
    assert not data.D.partial(1).partial(1).a
    xh=-(2.*ey*xd*yd+(dy+x*ey)*yh+v(data.D.partial(0).partial(0))*yd.square()
          +2.*v(data.D.partial(1).partial(0))*yd)/v(data.E)
    X=D2(x,xd,xh);Y=D2(y,yd,yh)
    p,q,b,u,g0=[D2(bracket(F(v)))for v in data.diag['pivots']]
    f=D2(bracket(F(data.diag['f'])));Z=D2(bracket(F(data.diag['image'])))
    n,m=D2(bracket(data.n1[1])),D2(bracket(data.n2[1]))
    # Reciprocal-thickness curvature formulas, as a check on recovering
    # the diagonal entries first in d5gc_raybound.
    a=(p/b+(b-1.)/b.square()/X)/(n-1.)/f
    d=((1.-u)/u.square()/Y-q/u)/(m-1.)/f
    cv=[a,(b-1.)/((n-1.)*b*X*f),(1.-u)/((m-1.)*u*Y*f),d]
    dist=[f*n*b*X,f*(g0-X-Y),f*m*u*Y,f*Z]
    return cv,dist
def optics(data):
    items,w=bundle(data)
    return (*[D2(v.i)for v in items[:5]],[D2(v.i)for v in items[5]]),w
def mean(v,w):
    weight=3.*w.total()
    means=np.array([((v[j]*w).total()/weight).pair()for j in range(3)])
    return v-Interval(means[:,0,None,None],means[:,1,None,None])
def signal(mid,region,delta,w):
    out=[]
    for obj,allowed in zip(mid,region):
        y=obj.i+delta*obj.d+.5*delta.square()*allowed.h
        v=obj.d+delta*allowed.h
        out.append([mean(t,w)for t in (y,v,allowed.h)])
    return list(zip(*out))
def moments(data,inputs,w,l,r):
    s=(l+r)/2;delta=rational_span(l-s,r-s)
    rc,vc=full(geometry(data,s,s),inputs)
    ri,vi=full(geometry(data,l,r),inputs) if r!=l else (rc,vc)
    R,Rp,Rh=signal(rc,ri,delta,w);V,Vp,Vh=signal(vc,vi,delta,w)
    dot=lambda a,b:pair(a,b,w)
    norm=lambda a:sum((v.square()*w).total()for v in a)
    a=norm(V);b=dot(R,V);d=-b/a
    G,H,K=[[x+d*y for x,y in zip(u,v)]for u,v in ((R,V),(Rp,Vp),(Rh,Vh))]
    # E = min_d ||R+dV||^2, all components already centered separately
    # per field over the three colours AND the complete physical pupil.
    base=box(2500.)/9./max(1.,float(w.total().h))
    v0=base*norm(G);v1=2.*base*dot(G,H)
    v2=2.*base*(norm(H)+dot(G,K)-(dot(H,V)+dot(G,Vp)).square()/a)
    return dict(l=str(l),r=str(r),value=v0.pair(),slope=v1.pair(),curvature=v2.pair(),focus_mm=d.pair())
def run(tag='d5gc_curvature',maxlevel='6',minimum='.0001'):
    t0=time.process_time()
    a=PathGeometry();v,w=optics(a)
    checks=[]
    audit=json.loads(Path('runs/d5gc_certRays.json').read_bytes())
    for j in [0,10,20]:
        s=F(j,20)
        row=moments(a,v,w,s,s)
        row['reference']=audit[j]['focus']
        assert row['value'][0]-2.e-10<row['reference']<row['value'][1]+2.e-10
        checks.append(row);print('check',row,flush=True)
    leaves=[];stack=[(F(0),F(1),0)];coverage=[]
    while stack:
        l,r,level=stack.pop()
        m=moments(a,v,w,l,r)
        coverage.append([str(l),str(r),level,m['curvature'][0]])
        if F(m['curvature'][0])>F(minimum) or level>=int(maxlevel):
            print('curvature',l,r,m['curvature'],round(time.process_time()-t0,2),flush=True)
            leaves.append(m);continue
        s=(l+r)/2
        stack.extend([(s,r,level+1),(l,s,level+1)])
    assert sum(F(v['r'])-F(v['l'])for v in leaves)==1
    mu=min(F(b['curvature'][0])for b in leaves)
    rec=dict(cases=checks,domain=coverage,leaves=leaves,mu=float(mu),positive=mu>0,elapsed=time.process_time()-t0,
        inputs={str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest()for p in
                [__file__,'r2_path.py','d5gc_raybound.py','d5gc_certificate.py','runs/d5gc_certificate.json','runs/r3_pupil.npz']})
    if mu>0:
        g=min(F(0),F(checks[0]['slope'][0]))
        benefit=g*g/(2*mu);lower=F(checks[0]['value'][0])-benefit
        rec.update(max_improvement=float(bracket(benefit).h),minimum_lower=float(bracket(lower).l))
        print('strong convexity',rec['mu'],rec['max_improvement'],rec['minimum_lower'],flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(rec,indent=2)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
