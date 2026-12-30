"""Rational checks of the fixed-shape cubic and the dispersion invariant.
All identities are dimensionless, orientation conventions in D5_SAG.md.
No assertion on full nonlinear optical feasibility.
"""
import json,sys,time,random
from pathlib import Path
from fractions import Fraction as F
one=F(1);zero=F(0)
def rays(R,H,l,W,n,m,C,k,exact_z=None):
    # Compute four-surface sums in determinant form at the actual scale.
    h,q,u,v=one,zero,zero,one
    S=Q=zero
    for j,(x,y,d) in enumerate(((one,n,H/C),(n,one,W/C),(one,m,m*k),(m,one,zero))):
        c=[R*C,C,l*C,zero][j]
        if j==3:c=-(one+u)/(h*(m-one))
        if j==2 and exact_z is not None:
            c=(u-exact_z)/((m-one)*h)
            l=c/C
        ik=u+x*c*h;il=v+x*c*q
        a,b=u-(y-x)*c*h,v-(y-x)*c*q
        w=h*(u/(x*x)-a/(y*y))
        S+=w*ik**2;Q+=w*ik*il
        if j==2:B=h;z=a
        h+=d*a/y;q+=d*b/y;u=a;v=b
    assert u==-1
    return l,B,z,h,S,Q
def small(R,H,l,W,n,m):
    a,b,u,v=one,zero,zero,one
    S=Q=zero
    for p,q,c,d in ((one,n,R,H),(n,one,one,W),(one,m,l,zero)):
        t=c*(q-p)/(p*q);J=p*q*c*c
        i=u+p*c*a;j=v+p*c*b
        u-=c*(q-p)*a;v-=c*(q-p)*b
        S+=t*(2*a**2*i**2-J*a**4)+d*u**4/q**3
        Q+=t*(a*b*i**2+a**2*i*j-J*a**3*b)+d*u**3*v/q**3
        a+=d*u/q;b+=d*v/q
    return a,b,u,v,S,Q
def dispersion(R,H,l,W,n,m,C,k,N,M):
    a,b,u,v=one,zero,zero,one
    for i,j,c,d in ((one,N,R*C,H/C),(N,one,C,W/C),(one,M,l*C,m*k)):
        u-=(j-i)*c*a;v-=(j-i)*c*b
        a+=d*u/j;b+=d*v/j
    B,_,Z,_,_,_=small(R,H,l,W,n,m)
    A=B+k*C*Z;c4=-(1+C*Z)/((m-1)*A)
    u-=(1-M)*c4*a;v-=(1-M)*c4*b
    return a+A*u,b+A*v
def run(tag='d5_sagexact',ncase='1200',seed='351027'):
    rng=random.Random(int(seed));t=time.monotonic()
    ncase=int(ncase)
    cnt=zero_count=nonzero=flat_second=forced=0
    zero_m=zero_m2=decrease=0
    while cnt<ncase:
        R,H,l,W=[F(rng.randint(-17,19),rng.randint(2,16)) for k in range(4)]
        C=F(rng.randint(-20,22),rng.randint(1,10));k=F(rng.randint(1,14),rng.randint(2,15))
        if not C:continue
        n,m=[1+F(rng.randint(2,21),rng.randint(5,24))for j in range(2)]
        if cnt%7==0:R=zero
        if cnt%9==0:W=zero
        if cnt%11==0:H=zero
        if cnt%13==0:l=one
        wanted={0:zero,1:-m,2:-m*m,3:-one}.get(cnt%10)
        try:la,B,z,A,S,Q=rays(R,H,l,W,n,m,C,k,wanted)
        except ZeroDivisionError:continue
        if A==0:continue
        B0,b,Z,v,S0,Q0=small(R,H,la,W,n,m)
        assert B0==B and C*Z==z and B*v-b*Z==1
        L=(m+z)*(m*m+z)/(m*m*(m-1)**2)
        h=(m+z)*L-z**3/m**2;g=-1-(m+z)*(1+z)/(m*(m-1))
        T=C*k*(m+z)
        ds=S-C**3*S0-h*B;dq=C*Q-C**3*Q0-h*b-C*g
        assert ds==L*Z*T and dq==L*v*T
        assert v*S-Z*C*Q==C**3*(v*S0-Z*Q0)+m*(1+z)*L
        if z==0:zero_count+=1
        if z==-m:zero_m+=1
        if z==-m*m:zero_m2+=1
        if wanted is not None:forced+=1
        if L:
            assert T==(ds*Z+dq*v)/(L*(Z*Z+v*v))
            nonzero+=1
        # Same shape and C, vary k: the change in the projected colour
        # quantity has a product of two index increments (possibly the same).
        for dn,dm in ((F(1,250),zero),(zero,-F(1,330)),(F(1,170),-F(1,440))):
            N=n+dn;M=m+dm
            _,_,Zi,vi,_,_=small(R,H,la,W,N,M)
            if B+(k+1)*z==0:continue
            o,i=dispersion(R,H,la,W,n,m,C,k,N,M)
            p,j=dispersion(R,H,la,W,n,m,C,k+1,N,M)
            assert v*(p-o)-Z*C*(j-i)==-dm*C*(m+z)*(v*Zi-Z*vi)/(M*(m-1))
            flat_second+=1
        cnt+=1
    rep=dict(samples=cnt,seed=int(seed),z0=zero_count,zm=zero_m,zm2=zero_m2,singular_and_forced=forced,
        thickness_recovered=nonzero,chromatic_comparisons=flat_second,cpu_wall=time.monotonic()-t)
    Path('runs/'+tag+'.json').write_text(json.dumps(rep,indent=1)+'\n')
    print(rep,flush=True)
if __name__=='__main__':run(*sys.argv[1:])
