"""Exact construction and curvature sign gates on the family of unchanged
three-colour Gaussian powers and BFL. Geometry in millimetres."""
from r3_response import *
from r2_path import sine_cosine,grid
import numpy as np
from base import load,measure


def build():
    c,t,g,u,n,m,A,F,f=origin()
    q=polynomials(n,m,A,F)
    U,G,H,J,T,Y,E,B,Z,C=q
    a=sp.Rational(f)
    geom=[(C,U*E*Y*a),(B*T,U*E*Y*a),(Z,U*E*a),(J,U*a),
          (U*E*Y**2*a,T*C),(U*G*E*a,T),(U*a,U**0)]
    for (x,y),ex in zip(geom,[v/f for v in c]+[t*f,g*f,u*f]):
        assert x.eval(u)/y.eval(u)==sp.Rational(ex)
    # If the front aperture sits on the first vertex plane, the first
    # surface has nonnegative curvature, and the ray leaving face two
    # at three degrees must have a real direction. sin(3 deg) > 0.052.
    assert sine_cosine(3.)[0].l>0.052
    s=sp.Rational(52,1000)
    z1=C+s*(C+B*Y);z2=C-s*(C+B*Y)
    return q,geom,(z1,z2),f,u


def rayconstraint():
    q,geom,(z1,z2),f,u=build()
    U,G,H,J,T,Y,E,B,Z,C=q
    d=json.loads(Path('runs/r3response.json').read_text())['actual']
    assert d['counts']['pass']==2
    # The exact root isolation step in r3_response is repeated here before
    # outer rounding, so that evaluating a rounded saved interval is optional.
    w,cert=signs(*target(Q(0)))
    assert cert['segments']==d['segments']
    assert w==q
    cells=[s for s in cert['segments'] if s['reason']=='pass']
    a=sp.Rational('0.39286383366');b=sp.Rational('0.41764335610')
    for row in cells:
        l,r=row['range_U']
        assert l-float(a)>1.e-13 and float(b)-r>1.e-13
    isolated=sp.intervals([z1,z2,C,Y,E],eps=sp.Rational(1,10**15),inf=a,sup=b,strict=True)
    print('critical rays',[(float(l*f),float(r*f),list(j)) for (l,r),j in isolated])
    left=a;include=[]
    for (l,r),_ in isolated+[((b,b),{})]:
        mid=(left+l)/2
        if C.eval(mid)*E.eval(mid)*Y.eval(mid)>=0 and z1.eval(mid)*z2.eval(mid)>=0:
            include.append([left,l])
        if l!=b:include.append([l,r])
        left=r
    # Any cell that contains a denominator singularity is still included at
    # this step. Drop the poles only if the chief prerequisites fail there.
    print('outer',[(float(a*f),float(b*f))for a,b in include])
    return q,geom,f,u


def inspect():
    q,geom,f,u=rayconstraint()
    z0,i,s=load('r3focus')
    def run(d):
        p=[float(a.eval(d)/b.eval(d))for a,b in geom]
        c0,c1,c2,c3,t,g,u=p
        z=np.array([100*c0,100*c1,100*c2,.1*t,.1*g,.1*u,0.,.5,float(f-100)])
        val,viol,st=measure(z,i,s,k=5,eps=0.)
        x=val
        if st[0]!=0.:
            z[6]=z0[6]
            x,viol,st=measure(z,i,s,k=5,eps=0.)
        print('%9.5f top %9.3f c %.4f gap %.5f stopfactor %.3f rms %.4g viol %.6g'%(
            u,t,c1,g,1+t*c1,x,viol))
    for v in [39.68,40.,40.5,41.,41.2,41.35,41.38,41.5,41.8,42.,42.18]:
        run(Q(v)/f)
    run(u)


if __name__=='__main__':inspect()
