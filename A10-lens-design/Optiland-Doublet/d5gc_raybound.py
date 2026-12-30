"""Rigorous real-ray comparison along the proved BPH5 transfer path.

Mean-value enclosures of four scalar moments remove the detector direction
and per-field centroids exactly. No appeal to a sampled score or to the
monotonicity of the real optical objective.
"""
from d5gc_certificate import recipe,Poly,F,comb
from r2_path import Interval,box,bracket,sine_cosine
import numpy as np,json,sys,hashlib,time
from pathlib import Path
from functools import lru_cache

def rational_span(lo,hi):
    assert lo<=hi
    return Interval(bracket(lo).l,bracket(hi).h)
def polynomial_interval(p,yl,yr,sl,sr):
    terms={}
    for (i,j),v in p.a.items():
        for k in range(j+1):
            terms[i,k]=terms.get((i,k),F(0))+v*comb(j,k)*sl**(j-k)*(sr-sl)**k
    if not any(terms.values()):return box(0.)
    coeff=Poly(terms).bernstein(yl,yr)
    return rational_span(min(map(min,coeff)),max(map(max,coeff)))
class PathGeometry:
    def __init__(self):
        diag,R,D,E=recipe()
        saved=json.loads(Path('runs/d5gc_certificate.json').read_bytes())
        assert all(saved[k]==diag[k]for k in ['inputs','q','pivots','image','X','Y','f'])
        assert saved['regular_real_roots_in_triangle']==1
        self.diag=diag;self.R=R;self.D=D;self.E=E
        self.Rs=R.partial(1);self.Ry=R.partial(0)
        self.xp=(D.partial(0)*E-D*E.partial(0))*self.Rs-D.partial(1)*E*self.Ry
        self.den=E*E*self.Ry
        raw=json.loads(Path('models/r3fit90172.report.json').read_bytes(),parse_float=F)
        self.n1,self.n2=[h['refractive_indices_FdC']for h in raw['geometry']['elements']]
    @lru_cache(None)
    def root(self,s):
        a=F(815,1000);b=F(816,1000)
        for _ in range(56):
            w=(a+b)/2
            if self.R(w,s)>0:a=w
            else:b=w
        assert self.R(a,s)>=0 and self.R(b,s)<=0
        x=-polynomial_interval(self.D,a,b,s,s)/polynomial_interval(self.E,a,b,s,s)
        return (a,b),x
    def points(self,sl,sr):
        sc=(sl+sr)/2
        (ya,yb),xa=self.root(sl);(yc,yd),xb=self.root(sr);(ye,yf),xc=self.root(sc)
        # The exact polynomial signs in the companion certificate prove
        # monotonicity of X and Y throughout the full unit interval.
        value=lambda p:polynomial_interval(p,yc,yb,sl,sr)
        X=Jet(xc,Interval(xa.l,xb.h),value(self.xp)/value(self.den))
        Y=Jet(rational_span(ye,yf),rational_span(yc,yb),-value(self.Rs)/value(self.Ry))
        assert X.d.l>0. and Y.d.h<0.
        p,q,b,u,g0=[jet(bracket(F(z)))for z in self.diag['pivots']]
        f=jet(bracket(F(self.diag['f'])));Z=jet(bracket(F(self.diag['image'])))
        n,m=jet(bracket(self.n1[1])),jet(bracket(self.n2[1]))
        e=X*b;k=Y*u
        a=(1.-p*e)/b;v=(1.-q*k)/u
        c=[(1.-a)/((n-1.)*e*f),(b-1.)/((n-1.)*e*f),
           (1.-u)/((m-1.)*k*f),(v-1.)/((m-1.)*k*f)]
        g=(g0-X-Y)*f
        t=[n*e*f,g,m*k*f,Z*f]
        return c,t
class Jet:
    def __init__(self,c,i=None,d=None):
        self.c=box(c);self.i=box(i) if i is not None else self.c
        self.d=box(d) if d is not None else box(0.)
    def __neg__(self):return Jet(-self.c,-self.i,-self.d)
    def __add__(self,v):
        v=jet(v);return Jet(self.c+v.c,self.i+v.i,self.d+v.d)
    __radd__=__add__
    def __sub__(self,v):return self+(-jet(v))
    def __rsub__(self,v):return jet(v)+(-self)
    def __mul__(self,v):
        v=jet(v)
        return Jet(self.c*v.c,self.i*v.i,self.d*v.i+self.i*v.d)
    __rmul__=__mul__
    def square(self):return Jet(self.c.square(),self.i.square(),self.i*self.d*2.)
    def root(self):
        x=self.i.root()
        return Jet(self.c.root(),x,self.d/(x*2.))
    def reciprocal(self):
        return Jet(self.c.reciprocal(),self.i.reciprocal(),-self.d/self.i.square())
    def __truediv__(self,v):return self*jet(v).reciprocal()
    def __rtruediv__(self,v):return self.reciprocal()*jet(v)
def jet(v):return v if isinstance(v,Jet)else Jet(v)

def bundle(data):
    src=np.load('runs/r3_pupil.npz')
    stamp=json.loads(Path('runs/r3_pupil.json').read_bytes())
    for key in ('nodes','angles'):
        assert hashlib.sha256(src[key].tobytes()).hexdigest()==stamp['sha256'][key]
    angles=np.array([[v.pair()for v in sine_cosine(a)]for a in (0.,1.5,3.)])
    assert np.array_equal(angles,src['angles'])
    def col(a,k):
        return jet(Interval(a[:,k,0,None,None],a[:,k,1,None,None]))
    sa,ca=col(angles,0),col(angles,1)
    U,V,W=src['nodes'].T
    X=Jet(box(U[None,None])*6.25);Y=Jet(box(V[None,None])*6.25)
    assert len(U)==1024 and min(W)>0.
    def refr(q):
        v=np.array([bracket(a).pair()for a in q])
        return Jet(Interval(v[None,:,0,None],v[None,:,1,None]))
    n,m=refr(data.n1),refr(data.n2)
    return (X,Y,jet(0.),sa,ca,[1./n,n,1./m,m]),box(W[None,None,:])
def full(optic,bundle):
    X,Y,l,p,w,ratios=bundle
    c,t=optic
    for a,b,eta in zip(c,t,ratios):
        # Unit direction and a connected spherical cap give the short
        # intersection by rationalizing the quadratic. No small-angle terms.
        B=w-a*(X*l+Y*p);rho=X.square()+Y.square()
        assert B.i.l.min()>0.
        inc=(B.square()-a.square()*rho).root()
        q=a*rho/(B+inc)
        x,y,h=X+q*l,Y+q*p,w*q
        nz=1.-a*h
        assert nz.i.l.min()>0.
        k=(1.-eta.square()*(1.-inc.square())).root()-eta*inc
        l,p,w=eta*l-k*a*x,eta*p-k*a*y,eta*w+k*nz
        assert w.i.l.min()>0.
        X=x+(b-h)*l/w;Y=y+(b-h)*p/w
    return [X,Y],[l/w,p/w]
def centered(v,w):
    out=[]
    for a in v:
        z=a.c
        # Frozen binary test vectors are arbitrary. Their centering uses
        # the exact mathematical sum of the binary quadrature weights.
        h=box((z.l+z.h)*.5)
        denom=w.total()*3.
        m=[((h[k]*w).total()/denom).pair()for k in range(3)]
        out.append(h-Interval(np.array(m)[:,0,None,None],np.array(m)[:,1,None,None]))
    return out
def pair(u,v,w):
    return sum((a*b*w).total()for a,b in zip(u,v))
def certify(data,inputs,weight,sl,sr):
    R,V=full(data.points(sl,sr),inputs)
    P=centered(R,weight);B=centered(V,weight)
    t=(sr-sl)/2
    delta=rational_span(-t,t)
    def moment(test,rays):
        c=pair(test,[k.c for k in rays],weight)
        d=pair(test,[k.d for k in rays],weight)
        return c+delta*d
    pr=moment(P,R);pv=moment(P,V)
    br=moment(B,R);bv=moment(B,V)
    assert bv.l>0.
    alpha=pv/bv
    h=pr-alpha*br
    den=pair(P,P,weight)-2.*alpha*pair(P,B,weight)+alpha.square()*pair(B,B,weight)
    assert den.l>0.
    normalizer=box(max(1.,float(weight.total().h)))
    lower=(h.square()/den*2500./9./normalizer).l
    return dict(sl=str(sl),sr=str(sr),lower=float(lower),signal=h.pair(),norm2=den.pair(),
                tilt=alpha.pair(),vv=bv.pair())
def run(tag='d5gc_raybound',threshold='.0044',limit='6'):
    threshold=F(threshold);tic=time.process_time()
    data=PathGeometry();inputs,weight=bundle(data)
    leaves=[];stack=[(F(0),F(1),0)];stats=[]
    while stack:
        l,h,level=stack.pop()
        b=certify(data,inputs,weight,l,h)
        stats.append([str(l),str(h),level,b['lower']])
        if F(b['lower'])>threshold or level>=int(limit):
            print('leaf',l,h,b['lower'],round(time.process_time()-tic,3),flush=True)
            leaves.append(b);continue
        c=(l+h)/2;stack.extend([(c,h,level+1),(l,c,level+1)])
    assert sum(F(v['sr'])-F(v['sl'])for v in leaves)==1
    lower=min(v['lower']for v in leaves)
    rec=dict(recipe=data.diag,threshold=str(threshold),min=lower,passes=F(lower)>threshold,
             tested=len(stats),timing_cpu=time.process_time()-tic,leaf_bounds=leaves,
             weights=weight.total().pair(),stages=stats,digests={str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest()
                 for p in ['runs/r3_pupil.npz','runs/r3_pupil.json','runs/d5gc_certificate.json','r2_path.py',__file__]})
    Path('runs/'+tag+'.json').write_text(json.dumps(rec,indent=1)+'\n')
    print('uniform score bound',len(leaves),lower,rec['passes'],flush=True)
if __name__=='__main__':run(*sys.argv[1:])
