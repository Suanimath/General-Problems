"""Open the first lens while holding its two momenta fixed.
Rational resultant analysis for three harmonic modes and Petzval.
The resultant only supplies necessary equations, not feasibility.
"""
from d5_rankexact import trace,identities
from fractions import Fraction as F
import json,sys,time,random
from pathlib import Path
one=F(1)
def parameters(x,u,n,g):
    S,Q,E,P=g
    c=-x/(n-1);i=-x/(n*n)
    s=S-i*c*c;q=Q-i*c;e=E-i
    a=(n*u-x)/(n-1);l=a/x;k=1-l
    B=x/n**2-u
    s0=-B*a*a;s1=s
    r0=u*q-u*s/x+B*a*(u-x)/(n-1);r1=(u-x)/x*s
    p0=P+x/n;p1=(u-x)/n
    d0=-B*(a*a*e-2*a*l*q+s*l*l)
    d1=s*e-q*q+2*B*k*(a*q-s*l)
    d2=-B*s*k*k
    return s0,s1,r0,r1,p0,p1,d0,d1,d2
def invariants(x,u,n,m,target,z,e):
    s0,s1,r0,r1,p0,p1,d0,d1,d2=parameters(x,u,n,target)
    a=m*u-z;b=m+z;L=u-z
    D=(m*m*u-z)/(m*m*(m-1)**2)
    H=(m*m+z)/(m*m*(m-1)**2)
    r=r0+r1*e
    base=D*a*L+H*b*(1+z)
    T=r+base;W=z*T+a*base
    J=z*T+a*H*b*(1+z)
    Y=J+H*b*b*(1+z)
    s=s0+s1*e;p=p0+p1*e;det=d0+e*(d1+d2*e)
    F=J*s*p-e*W*Y/m
    G=J*det-e*m*m*D*L*T*T
    return F,G,J.subs(e,0) if hasattr(J,'subs') else J,T,W
def verify(ncase=1200):
    rng=random.Random(93117);ok=0
    while ok<ncase:
        n,m=[1+F(rng.randint(1,22),rng.randint(1,35))for i in range(2)]
        x,u,h,g,k,z=[F(rng.randint(-24,29),rng.randint(2,19))for i in range(6)]
        if x*u*h==0:continue
        if ok%6==0:z=F(0)
        if ok%6==1:z=-m
        if ok%6==2:z=-m*m
        if ok%6==3:z=u
        c1=-x/(n-1);c2=(u-x)/((n-1)*h)
        t=(h-1)/x
        try:U,V,B,A,s,q,e,p=trace(n,m,c1,c2,t,g,z,k)
        except ZeroDivisionError:continue
        assert U==u
        # Restore the actual chief, then add the front contribution.
        h1=-V/u
        E=e-2*h1*q+h1*h1*s;Q=q-h1*s
        w=-x/n**2;v=h*(x/n**2-u);a=x+n*c2*h;b=1+n*c2*t
        T=(s+w*c1**2+v*a*a,Q+w*c1+v*a*b,E+w+v*b*b,p+(n-1)*(c1-c2)/n)
        f,y,*_=invariants(x,u,n,m,T,z,1/h)
        assert f==0 and y==0
        ok+=1
    return ok
def algebra(total=4):
    import sympy as sp
    from sympy import Rational as r
    z,e=sp.symbols('z e')
    reports=[]
    for k in range(total):
        x,u,n,m=-r(2+k,5+k),r(9+k,5+2*k),r(8+k,5+k),r(7+2*k,5+k)
        target=[r(3,5),r(1,4),r(1,100),r(4+k,5)]
        A,B,J,T,W=invariants(x,u,n,m,target,z,e)
        J=sp.factor(J)
        R=sp.Poly(sp.resultant(A,B,e),z)
        d=[sp.degree(p,e) for p in (A,B)]+[sp.degree(p,z)for p in (A,B)]
        coeff,factors=sp.factor_list(R)
        rep=dict(values=list(map(str,[x,u,n,m,*target])),degrees=list(map(int,d)),zero_thickness=str(J),
            result_degree=int(R.degree()),factors=[[int(p.degree()),int(v),str(p.as_expr())]for p,v in factors])
        reports.append(rep)
        print(k,d,int(R.degree()),[(str(p.as_expr())if p.degree()<6 else 'deg='+str(p.degree()),v)for p,v in factors],flush=True)
    return reports
def run(tag='d5_ringExact',N='1200',nst='4'):
    t=time.monotonic()
    n=verify(int(N));print('rational',n,flush=True)
    reps=algebra(int(nst))
    Path('runs/'+tag+'.json').write_text(json.dumps(dict(exact=n,tests=reps,elapsed=time.monotonic()-t),indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
