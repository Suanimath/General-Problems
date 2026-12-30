"""Lower one of two cubic constraints by cancelling a last-face factor.
Exact polynomial tests in the reciprocal second-face height t and z.
"""
import sympy as sp
from d5_ringexact import parameters,invariants
import json,sys,time
from pathlib import Path
def witness(x,u,n,m,g,z,t):
    F,G,J0,T,W=invariants(x,u,n,m,g,z,t)
    s0,s1,r0,r1,p0,p1,d0,d1,d2=parameters(x,u,n,g)
    a=m*u-z;b=m+z;L=u-z
    A=(m*m*u-z)*L/(m*m*(m-1)**2)
    B=(m*m+z)*(1+z)/(m*m*(m-1)**2)
    base=a*A+b*B;J=J0+z*r1*t
    U=s0+s1*t;p=p0+p1*t;det=d0+d1*t+d2*t*t
    R=z*z*det-m**3*B*p*U+t*m*m*(base**2+(B-A)*W)
    assert sp.expand(J*R-z**2*G+m**3*B*F)==0
    d=sp.Poly(R,t,z)
    assert d.degree(t)<=2 and d.degree(z)<=4
    r=sp.Poly(sp.resultant(F,R,t),z)
    raw=sp.Poly(sp.resultant(F,G,t),z)
    Wstar=sp.expand(W.subs(t,-s0/s1))
    den=-J0*(z*r1)**2*A*B*a**2*b**2/m
    assert sp.expand(r.as_expr()*den-z**6*raw.as_expr())==0
    # When s=0 and W=0 the usual reconstruction is 0/0.
    short=sp.exquo(r,sp.Poly(Wstar*z**4,z))
    c,q=sp.factor_list(short)
    y=sp.exquo(raw,sp.Poly(Wstar*J0*A*B*a**2*b**2,z))
    assert y.monic()==short.monic()
    return dict(degrees=[int(i)for i in [raw.degree(),r.degree(),short.degree()]],
               counts=[[int(p.degree()),int(k)]for p,k in q],Wstar=str(sp.factor(Wstar)),
               raw_den=str(sp.factor(den)),monic=list(map(str,short.monic().all_coeffs())))
def run(tag='d5_ringPoly',num='8'):
    z,t=sp.symbols('z t')
    rows=[];start=time.monotonic()
    q=sp.Rational
    for k in range(int(num)):
        x,u,n,m=-q(2+k,5+k),q(9+k,5+2*k),q(8+k,5+k),q(7+2*k,5+k)
        g=[q(3,5),q(1,4),q(1,100),q(4+k,5)]
        if k>=4:
            x=-x;u=-u*q(2,3);m=q(153+k,100)
            g=[q(3,5)+q(1,10+k),q(-1,3+k),q(2,k+3),q(2,k+1)]
        w=witness(x,u,n,m,g,z,t)
        w.update(params=list(map(str,[x,u,n,m,*g])))
        rows.append(w)
        print(k,w['degrees'],w['counts'],w['Wstar'],flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(dict(count=len(rows),tests=rows,elapsed=time.monotonic()-start),indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
