"""Directed intervals for a feasible *physical* path, not a floating-point judge proof.

Grid data are the binary64 quadrature samples used in the pinned implementation.
The sensor and fourth-surface curvature are interpolated together. No element,
physical stop, material or ray-aiming convention changes at either endpoint.
"""
import json
import math
from pathlib import Path
import numpy as np
from base import load, save, measure


REAL = np.float64

def down(x): return np.nextafter(x, -np.inf)
def up(x): return np.nextafter(x, np.inf)


class Interval:
    __array_priority__ = 1100
    def __init__(self, low, high=None):
        self.l = np.asarray(low, dtype=REAL)
        self.h = self.l if high is None else np.asarray(high, dtype=REAL)
    def __neg__(self): return Interval(-self.h, -self.l)
    def __add__(self, x):
        x = box(x)
        return Interval(down(self.l+x.l), up(self.h+x.h))
    __radd__ = __add__
    def __sub__(self, x): return self + (-box(x))
    def __rsub__(self, x): return box(x) + (-self)
    def __mul__(self, x):
        x = box(x)
        a, b, c, d = self.l*x.l, self.l*x.h, self.h*x.l, self.h*x.h
        return Interval(down(np.minimum(np.minimum(a,b), np.minimum(c,d))),
                        up(np.maximum(np.maximum(a,b), np.maximum(c,d))))
    __rmul__ = __mul__
    def reciprocal(self):
        assert np.all((self.l>0)|(self.h<0))
        return Interval(down(1./self.h), up(1./self.l))
    def __truediv__(self, x): return self * box(x).reciprocal()
    def __rtruediv__(self, x): return box(x) * self.reciprocal()
    def square(self):
        a, b = self.l*self.l, self.h*self.h
        return Interval(np.where((self.l<=0)&(self.h>=0), 0., down(np.minimum(a,b))),
                        up(np.maximum(a,b)))
    def root(self):
        assert np.min(self.l) > 0
        return Interval(down(np.sqrt(self.l)), up(np.sqrt(self.h)))
    def __getitem__(self, j): return Interval(self.l[j], self.h[j])
    def total(self):
        x = Interval(self.l.ravel(), self.h.ravel())
        while x.l.size > 1:
            if len(x.l)%2:
                x = Interval(np.r_[x.l,0.],np.r_[x.h,0.])
            x = x[0::2]+x[1::2]
        return x[0]
    def pair(self): return [float(self.l), float(self.h)]


def box(x): return x if isinstance(x, Interval) else Interval(x)


from functools import lru_cache
from fractions import Fraction


def bracket(x):
    if REAL is np.float64:
        v=float(x)
        return Interval(down(v) if v>x else v, up(v) if v<x else v)
    from decimal import Decimal, localcontext
    with localcontext() as ctx:
        ctx.prec=90
        v=REAL(str(Decimal(x.numerator)/Decimal(x.denominator)))
    a,b=down(v),up(v)
    # Compare exact representations. Do not depend on decimal parser rounding.
    assert Fraction(*a.as_integer_ratio())<=x<=Fraction(*b.as_integer_ratio())
    return Interval(a,b)


@lru_cache(None)
def sine_cosine(angle):
    # Exact binary64 inputs in degrees. Machin's identity and alternating
    # arctangent series bound pi to far better than 1e-35.
    assert 0. <= angle <= 3.
    if angle==0: return box(0.),box(1.)
    def series(d):
        return sum(Fraction((-1)**k,(2*k+1)*d**(2*k+1))for k in range(28))
    pi=16*series(5)-4*series(239)
    t=Fraction(angle)*pi/180
    # Round the argument on a rational lattice; the error is <=1e-32.
    t=Fraction(round(t*10**32),10**32)
    def poly(parity):
        f=sum((-1)**(k//2)*t**k/math.factorial(k)for k in range(parity,18,2))
        e=Fraction(1,10**31)
        return Interval(bracket(f-e).l,bracket(f+e).h)
    return poly(1),poly(0)


def grid(rings, spokes):
    # Same expression as challenge_evaluator.pupil_quadrature in v2.1.0.
    nodes, weights = np.polynomial.legendre.leggauss(rings)
    rho = np.sqrt((nodes + 1) / 2)
    phi = 2 * np.pi * np.arange(spokes) / spokes
    px = (rho[:, None] * np.cos(phi)).ravel()
    py = (rho[:, None] * np.sin(phi)).ravel()
    q = np.repeat(weights / (2 * spokes), spokes)
    return px, py, q


def make():
    z,i,s=load('plane')
    assert s==10
    z[8]=1.-2.e-8
    v,con,a=measure(z,i,s,5,0.)
    assert a[8]==6.25 and con<=0.
    save('r2edge',z,i,s,k=5,eps=0.)
    state=json.loads(Path('models/r2edge.json').read_text())['state']
    design=json.loads(Path('models/plane.report.json').read_text())
    rows=design['prescription']['surfaces'][1:]
    assert [1/u for u in state[:3]]==[s['radius_mm']for s in rows[:3]]
    assert state[4:7]==[s['thickness_after_mm']for s in rows[:3]]
    return design, 1./state[3], state[7]


class PathCheck:
    def __init__(self, d, r4, bfd):
        elements=d['geometry']['elements']
        rows=d['prescription']['surfaces'][1:]
        self.n=[box(1.)]+[a for e in elements for a in
                             (box(np.array(e['refractive_indices_FdC'])[:,None]),box(1.))]
        self.c=[1./box(row['radius_mm']) for row in rows]
        self.t=[box(row['thickness_after_mm']) for row in rows]
        self.dc=1./box(r4)-self.c[3]
        self.dt=box(bfd)-self.t[3]
        self.clear=np.array([s['clear_radius_mm']for s in rows])
        self.n_rays=0
        self.min_step=np.inf
        self.min_cos2=1.
        self.max_hit=np.zeros(4)
    def lens(self, u):
        return self.c[:3]+[self.c[3]+u*self.dc], self.t[:3]+[self.t[3]+u*self.dt]
    def paraxial(self,u):
        c,t=self.lens(u)
        h, v = box(1.), box(0.)
        for j in range(4):
            v-=c[j]*(self.n[j+1]-self.n[j])*h
            if j<3:h+=v*t[j]/self.n[j+1]
        f=-1./v[1,0]
        focus=-h/v
        color=focus[0,0]-focus[2,0]
        assert f.l>=99. and f.h<=101. and max(abs(color.l),abs(color.h))<.10
        assert t[3].l>=60.
        p=[]
        for j in (0,2):
            n=self.n[j+1][1,0]
            p.append((n-1.)*(c[j]-c[j+1]+(n-1.)*t[j]*c[j]*c[j+1]/n))
        V=[(k[1,0]-1.)/(k[0,0]-k[2,0])for k in (self.n[1],self.n[3])]
        assert p[0].h<0<p[1].l and V[0].h<V[1].l
        return f,dict(efl_mm=f.pair(),epd_mm=12.5,fno=(f/12.5).pair(),
                 bfd_mm=t[3].pair(),FC_mm=color.pair(),power_per_mm=[v.pair()for v in p],
                 abbe=[v.pair()for v in V])
    def trace(self, x,y,angle, u, grad=False):
        c,t=self.lens(u)
        X,Y=box(x)*6.25,box(y)*6.25
        m,w=sine_cosine(angle)
        l=box(0.)
        step=box(0.)
        self.n_rays+=len(x)*3
        for j in range(4):
            cur=c[j];eta=self.n[j]/self.n[j+1]
            rr=X.square()+Y.square()
            dot=X*l+Y*m
            B=w-cur*dot
            assert np.min(B.l)>0.
            a=(B.square()-cur.square()*rr).root()
            L=cur*rr/(B+a)
            if j==0:assert cur.l>0.
            else:self.min_step=min(self.min_step, float(np.min((step+L).l)))
            x,y=X+L*l,Y+L*m
            h=L*w
            self.max_hit[j]=max(self.max_hit[j],float(np.sqrt(np.max((x.square()+y.square()).h))))
            v=(1.-eta.square()*(1.-a.square()))
            self.min_cos2=min(self.min_cos2,float(np.min(v.l)))
            ct=v.root();K=ct-eta*a
            ll=eta*l-K*cur*x
            mm=eta*m-K*cur*y
            ww=eta*w+K*(1.-cur*h)
            assert np.min(ww.l)>0. and np.min((1.-cur*h).l)>0.
            step=(t[j]-h)/ww
            X=x+ll*step;Y=y+mm*step
            if grad and j==3:
                dc=self.dc
                da=(-B*dot-cur*rr)*dc/a
                dL=(dc*rr-L*(da-dc*dot))/(B+a)
                dx=dL*l;dy=dL*m;dh=dL*w
                dK=(eta.square()*a/ct-eta)*da
                dl=-(dK*cur+K*dc)*x-K*cur*dx
                dm=-(dK*cur+K*dc)*y-K*cur*dy
                dw=dK*(1.-cur*h)-K*(dc*h+cur*dh)
                ds=(self.dt-dh-step*dw)/ww
                dX=dx+dl*step+ll*ds
                dY=dy+dm*step+mm*ds
            l,m,w=ll,mm,ww
        self.min_step=min(self.min_step,float(np.min(step.l)))
        return (X,Y,dX,dY) if grad else (X,Y)
    def metric(self,u,n=16):
        px,py,q=grid(n,4*n)
        weight=box(q/q.sum())/3.
        def center(z):return z-(z*weight).total()
        value,grad=box(0.),box(0.)
        for angle in (0.,1.5,3.):
            x,y,b,d=map(center,self.trace(px,py,angle,u,True))
            value+=((x.square()+y.square())*weight).total()
            grad+=((x*b+y*d)*weight).total()*2.
        return value/3.*2500.,grad/3.*2500.
    def feasibility(self,u):
        f,stats=self.paraxial(u)
        px,py,_=grid(32,128)
        u0,v0,_=grid(16,64)
        a=2*np.pi*np.arange(720)/720
        b=2*np.pi*np.arange(256)/256
        x=np.r_[0.,px,u0,np.cos(a),.999999*np.cos(b)]
        y=np.r_[0.,py,v0,np.sin(a),.999999*np.sin(b)]
        max_dist=0.
        for j in range(13):
            angle=j*.25
            _,Y=self.trace(x,y,angle,u)
            if j:
                sa,ca=sine_cosine(angle)
                dist=Y[1,0]*ca/(f*sa)-1.
                max_dist=max(max_dist,abs(dist.l),abs(dist.h))
        assert max_dist<.005 and np.all(self.max_hit<self.clear)
        assert self.min_step>0. and self.min_cos2>0.
        # The first 3 surfaces are fixed, as is maximum hit height there.
        # Check all cap pairs on enlarged 9.0 and 11.1 mm mechanical radii.
        c,t=self.lens(u)
        def sag(k,r):return k*r*r/(1.+(1.-(k*r).square()).root())
        rad=[9.,9.,11.1,11.1]
        assert np.all(self.max_hit*1.001+1.e-7 < rad)
        gaps={}
        for j in range(4):
            assert np.max(abs(np.array(c[j].pair())))*rad[j]<.99
            for k in range(j+1,4):
                r=min(rad[j],rad[k])
                d=sum(t[j:k])
                edge=d+sag(c[k],r)-sag(c[j],r)
                separation=min(d.l,edge.l)
                assert separation>(1. if k==j+1 and j%2==0 else 0.)
                gaps[str((j,k))]=float(separation)
        assert c[0].l>0. and c[3].h<0. and t[0].l>2. and t[2].l>2.
        stats.update(max_distortion_fraction=float(max_dist), min_cos2=self.min_cos2,
                    min_travel_excluding_tangent_stop_mm=self.min_step,
                    max_hit_mm=self.max_hit.tolist(),blank_upper_radius_mm=rad,
                    min_gaps_mm=gaps)
        return stats


def main():
    d,R,B=make()
    sys=PathCheck(d,R,B)
    full=Interval(0.,1.)
    a,b=sys.metric(0.)[0],sys.metric(1.)[0]
    path=sys.metric(full)[1]
    dense=sys.metric(full,n=32)[1]
    print('old',a.pair(),'new',b.pair(),'dM/du',path.pair(),dense.pair())
    assert a.l>b.h and path.h<0. and dense.h<0.
    detail=sys.feasibility(full)
    assert a.l<=d['score']<=a.h
    rec=dict(plane_score=a.pair(),candidate_score=b.pair(),gain_direct=(a-b).pair(),
             derivative=path.pair(),dense_derivative=dense.pair(),
             min_guaranteed_drop=float(-path.h),last_R_mm=R, BFD_mm=B,
             n_ray_evaluations=sys.n_rays,geometric_checks=detail)
    print(json.dumps(rec,indent=2))
    Path("runs/r2_path.json").write_text(json.dumps(rec,indent=2)+"\n")


if __name__=='__main__':
    main()
