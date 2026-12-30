"""Four-target inverse in the first glass and air momenta.
All paraxial lengths use f_d as the unit. Full nonlinear scoring is separate.
"""
from fractions import Fraction as Fr
from pathlib import Path
import math,json
from random import Random
import numpy as np

def det(a,b):
    return a[0]*b[1]-a[1]*b[0]

def sub(*args):
    a,*b=args
    return tuple(v-sum(t[j] for t in b) for j,v in enumerate(a))

def mul(s,a):
    return s*a[0],s*a[1]

def coeff(n,m,q,x,y,z,Z,S,M,C):
    """After combining the two rear surfaces, all coefficients are quadratic or lower."""
    s=x**3/(n*n*(n-1)**2)
    l=(y-x/(n*n))*((n*y-x)/(n-1))**2
    Q=-((m*m+2*m)*(1+y)*z*z+(m*m+2*m**3)*(1-y*y)*z+m**4*(y**3+1))/(m*m*(m-1)**2)
    # beta = sum d_i I_i, telescoped in each glass
    beta=-x*x/(n*n*(n-1))+(y-x/(n*n))*(n*y-x)/(n-1) + ((1+y)*(1+1/m)*z+m*(1-y*y))/(m-1)
    K=(Z+x/n,S-s)
    L=(x/n-y,l)
    N=(q*(1+y),Q)
    T=(M,C-beta)
    W=(1,-(m*m+z)*(m+z)/(q*m*(m-1)**2))
    H=sub(K,L,N,mul(x,T))
    # Collinearity after eliminating r and u
    B=det(K,L)
    P=det(K,N)+z*det(K,T)
    d0=B+P
    d1=z*B+y*P
    e0=det(H,W)
    e1=(x-y)*det(N,W)
    return d0,d1,e0,e1,(K,L,N,T,W)

def phi(*args):
    d0,d1,e0,e1,_=coeff(*args)
    return d0*e1-d1*e0

def restore(n,m,q,x,y,z,Z,S,M,C):
    d0,d1,e0,e1,(K,L,N,T,W)=coeff(n,m,q,x,y,z,Z,S,M,C)
    w=-d0/d1 if abs(d1)>abs(e1) else -e0/e1
    k=1+y*w
    d=z*k-x*(1+z*w)
    H=sub(K,L,mul(k,N),mul(x,sub(T,mul(w,N))))
    D=q*(1+z/m)
    u=H[0]/(D*d)
    R=sub(T,mul(w,N),mul((1+z*w)*D*u,W))
    j=int(abs(K[1])>abs(K[0]))
    r=R[j]/K[j]
    a=1/(1-x*r)
    return r*a,w*a,u*k*a

def forward(n,m,q,x,y,z,E,g,U):
    """Independent trace of the two d-line basis rays."""
    a=1+x*E;b=a+y*g;A=b+z*U
    c=(-x/(n-1),(y-x)/((n-1)*a),(y-z)/((m-1)*b),-(z+1)/((m-1)*A))
    o=0*n+1;N=(o,n,o,m,o)
    h,k,p,v=1,0,0,1
    Z=S=M=C=L=P=0
    for j,t in enumerate((E,g,U,0)):
        ni,no=N[j:j+2]
        I=p+ni*c[j]*h
        J=v+ni*c[j]*k
        D=(no-ni)*c[j]
        pp=p-D*h;vv=v-D*k
        W=h*(pp/(no*no)-p/(ni*ni))
        ell=(1 if j<2 else q)*(p/ni-pp/no)
        Z+=h*ell;M+=k*ell
        S+=W*I*I;C+=W*I*J;L+=W*J*J;P+=D/(ni*no)
        p,v=pp,vv;h+=p*t;k+=v*t
    return (Z,S,M,C),(L,P),c,(a,b,A)

def exact(seed=1311):
    count=0
    rng=Random(seed)
    for mode in range(6):
        done=0
        while done<240:
            n,m,q=[Fr(rng.randint(1420,2100),1000) for _ in range(3)]
            x,y,z=[Fr(rng.randint(-380,400),130) for _ in range(3)]
            E,g,U=[Fr(rng.randint(20,1400),1200) for _ in range(3)]
            if mode==1:x=Fr(0)
            if mode==2:z=Fr(0)
            if mode==3:y=Fr(0)
            if mode==4:g=Fr(0)
            if mode==5:y=Fr(-1)
            args=n,m,q,x,y,z
            try:
                target=forward(*args,E,g,U)[0]
                f=phi(*args,*target)
                assert f==0,(args,target,f,(E,g,U))
                assert restore(*args,*target)==(E,g,U)
            except ZeroDivisionError:continue
            done+=1;count+=1
    return count

def symbolic():
    import sympy as s
    n,m,q,x,y,z,Z,S,M,C=s.symbols('n m q x y z Z S M C')
    d0,d1,e0,e1,_=coeff(n,m,q,x,y,z,Z,S,M,C)
    polys=[s.Poly(t,z,domain='EX') for t in [d0,d1,e0,e1]]
    deg=[p.degree() for p in polys]
    check=[s.factor(p.LC()) for p in polys]
    print('degrees',deg,'leading',[str(u)[:165] for u in check])
    print('quartic',s.factor(check[0]*check[3]-check[1]*check[2]))
    return list(map(int,deg))

if __name__=='__main__':
    print(exact())
    print(symbolic())
