"""Certified mechanical and d-line first-order optics bounds on the 31D box.

All sign decisions use exact rational arithmetic. A rational lower and
upper enclosure of each spherical square root gives conservative edge
and separation bounds. The on-axis ray is propagated with an affine
polynomial and an interval remainder, retaining signed correlations.
This module makes no statement about skew rays, distortion, MTF or yield.
"""
from fractions import Fraction as Q
from math import isqrt
from pathlib import Path
import json,sys,hashlib
from dataclasses import dataclass

N=31
zero=(Q(0),)*N
eta=Q(1,10000)
delta=Q(1,500)
stop_delta=Q(1,2000)
def new(v,j=None,w=0):
    b=list(zero)
    if j is not None:b[j]=Q(w)
    return Form(Q(v),tuple(b),Q(0))
@dataclass(frozen=True)
class Form:
    a:Q
    b:tuple
    rem:Q
    def linear(self):return sum(map(abs,self.b))
    def radius(self):return self.linear()+self.rem
    def lo(self):return self.a-self.radius()
    def hi(self):return self.a+self.radius()
    def __add__(x,y):
        if not isinstance(y,Form):y=new(y)
        return Form(x.a+y.a,tuple(a+b for a,b in zip(x.b,y.b)),x.rem+y.rem)
    __radd__=__add__
    def __neg__(x):return Form(-x.a,tuple(-i for i in x.b),x.rem)
    def __sub__(x,y):return x+(-y)
    def __mul__(x,y):
        if not isinstance(y,Form):
            return Form(x.a*y,tuple(a*y for a in x.b),x.rem*abs(y))
        r=abs(x.a)*y.rem+abs(y.a)*x.rem+x.radius()*y.radius()
        return Form(x.a*y.a,tuple(x.a*v+y.a*u for u,v in zip(x.b,y.b)),r)
    __rmul__=__mul__
    def __truediv__(x,y):return x*(1/Q(y))
    def summary(x):
        return dict(nominal=float(x.a),linear_radius=float(x.linear()),remainder=float(x.rem),
                    lower=float(x.lo()),upper=float(x.hi()),positive_exact=bool(x.lo()>0))

def sag_pair(c,r):
    v=1-(c*r)**2;assert v>0
    scale=10**35
    a=isqrt((v.numerator*scale**2)//v.denominator)
    assert a*a*v.denominator<=v.numerator*scale**2<(a+1)**2*v.denominator
    lower,upper=Q(a,scale),Q(a+1,scale)
    q=[c*r*r/(1+s)for s in (lower,upper)]
    return min(q),max(q)

def certify(key):
    assert key.startswith('x4')
    root=Path('models')
    file=root/(key+'.report.json')
    report=json.loads(file.read_text(),parse_float=Q)
    assert report['official'] and report['eligible'] and not report['violations']
    digest=hashlib.sha256((root/(key+'.optiland.json')).read_bytes()).hexdigest()
    assert digest==json.load(open('runs/'+key+'_audit.json'))['sha256']
    p=report['prescription'];rows=p['surfaces'];glass=report['geometry']['elements']
    j=p['stop_surface'];assert j==5 and len(rows)==15 and len(glass)==8
    R=[Q(s['clear_radius_mm']) for s in rows]
    stop=new(p['stop_radius_mm'],30,stop_delta)
    assert abs(R[j]-stop.a)<Q(1,10**9)
    assert stop.lo()>0 and stop.hi()<max(R[4],R[6])
    for i in [0,2,7,9,11,13]:R[i:i+2]=[max(R[i:i+2])]*2
    R[4:7]=[max(R[4:7])]*3
    c0=[1/Q(q['radius_mm'])if q['radius_mm']is not None else Q(0)for q in rows]
    d0=[Q(q['thickness_after_mm'])for q in rows]
    c=[new(x,i,eta*x)for i,x in enumerate(c0)]
    d=[new(x,15+i,delta)for i,x in enumerate(d0)]
    cap=min(1-max(abs(a.lo()),abs(a.hi()))*r for a,r in zip(c,R))
    assert cap>0
    pieces=[k for k,q in enumerate(rows)if q['material_after']!='AIR']
    assert pieces==[0,2,4,5,7,9,11,13]
    glass_index={k:Q(g['refractive_indices_FdC'][1])for k,g in zip(pieces,glass)}
    def separation(i,k,edge_only=False):
        h=sum(b.lo()for b in d[i:k])
        a=min(R[i],R[k])
        lo=sag_pair(c[k].lo(),a)[0]
        hi=sag_pair(c[i].hi(),a)[1]
        return h+lo-hi if edge_only else min(h,h+lo-hi)
    bounds=dict(cap=cap,centre_mm=min(d[i].lo()-2 for i in pieces),
        edge_mm=min(separation(i,i+1,True)-1 for i in pieces),
        pair_clearance_mm=min(separation(i,k)for i in range(14)for k in range(i+1,15)),
        bfd_mm=d[-1].lo()-12,ttl_mm=80-sum(v.hi()for v in d))
    A=new(1);C=new(0);n=Q(1)
    for k in range(15):
        m=glass_index.get(k,Q(1))
        C=C-c[k]*(m-n)*A
        if k==j:a=A
        A=A+d[k]*C/m;n=m
    assert C.hi()<0 and a.lo()>0
    el,eu=Q('23.52'),Q('24.48')
    fl,fu=Q('3.8'),Q('4.2')
    checks=dict(lowerE=1+el*C,upperE=-(1+eu*C),
        lowerF=a+2*fl*stop*C,upperF=-(a+2*fu*stop*C))
    assert el<-1/C.a<eu and fl<-a.a/(2*stop.a*C.a)<fu
    nominal=dict(E=float(-1/C.a),F=float(-a.a/(2*stop.a*C.a)))
    # Distinguish a certified positive margin from a failed enclosure.
    # A nonpositive enclosure need not be a physical counterexample.
    mech=all(v>0 for v in bounds.values())
    para=all(v.lo()>0 for v in checks.values())
    msg=dict(key=key,sha256=digest,report_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
        inputs='Exact decimal literals in the frozen report, dimensions in mm. d-line index fixed.',
        scope='Center and edge, spherical caps, all face separations, BFD, track, d-line EFL and F only. No statement on field, vignetting, distortion, MTF or yield.',
        half_width=dict(curvature_relative=float(eta),axial_step_mm=float(delta),stop_radius_mm=float(stop_delta)),
        exact_arithmetic=True,summary_rounded=True,nominal=nominal,mechanical_proved=mech,
        first_order_optics_proved=para,mechanical_lower_bounds={k:float(v)for k,v in bounds.items()},
        mechanical_positive={k:bool(v>0)for k,v in bounds.items()},
        E_lower=float(-1/C.lo()),E_upper=float(-1/C.hi()),
        positive_tests={k:v.summary()for k,v in checks.items()})
    Path('runs/'+key+'_proof.json').write_text(json.dumps(msg,indent=1)+'\n')
    print('box-proof',key,mech,para,nominal,[(k,float(v.lo()))for k,v in checks.items()],flush=True)
if __name__=='__main__':
    for q in sys.argv[1:]:certify(q)

