"""Pure fraction checks of a Seidel inverse for the entire back group.
f=1.  E in this file is half the conventional 2-component astigmatism
coefficient. No assumptions on aperture, viability or material matching.
"""
from fractions import Fraction as F
from pathlib import Path
import sys,json,random,math,time
one=F(1);zero=F(0)
def trace(n,m,c1,c2,t,g,z,k):
    a,b,u,v=one,zero,zero,one
    S,Q,D,E,P=[zero]*5
    r,w,y=zero,zero,zero
    for j,(ni,no,l) in enumerate([(one,n,t),(n,one,g),(one,m,k),(m,one,zero)]):
        if j==0:c=c1
        if j==1:c=c2
        if j==2:
            B=a;U=u;V=v;h=-v/u
            front=r,w,y
            c=(u-z)/((m-1)*a)
        if j==3:
            A=a;c=(one+u)/((1-m)*a)
            l=a
        ik=u+ni*c*a;il=v+ni*c*b
        phi=(no-ni)*c
        x=u-phi*a;d=v-phi*b
        W=a*(u/ni**2-x/no**2)
        r+=W*ik*ik;w+=W*ik*il;y+=W*il*il
        p=phi/(ni*no);J=ni*no*c*c
        S+=p*(2*a*a*ik*ik-J*a**4)+l*x**4/no**2
        Q+=p*(a*b*ik*ik+a*a*ik*il-J*a**3*b)+l*x**3*d/no**2
        D+=p*(a*a*il*il+b*b*ik*ik-J*a*a*b*b)+l*x*x*d*d/no**2
        E+=p*(2*a*b*ik*il-J*a*a*b*b)+l*x*x*d*d/no**2
        P+=p
        a,b,u,v=a+l*x,b+l*d,x,d
        assert a*v-b*u==1
    assert a==0 and b==1 and u==-1
    assert (S,Q,E)==(r,w,y) and D-E==P
    r,w,y=front
    s=S-r;q=Q-w+h*s;e=E-y+h*(Q-w+q)
    p=P-(n-1)*(c1-c2)/n
    return U,V,B,A,s,q,e,p
def identities(u,B,A,s,q,e,p,z,m):
    L=u-z;a=m*u-z;b=m+z;Y=m*m*(m-1)**2
    D=(m*m*u-z)/Y;H=(m*m+z)/Y
    T=u*q+D*a*L+H*b*(1+z)
    J=z*T+a*H*b*(1+z)
    E=m*T-a*q
    # The equalities are checked without dividing by any of the pivots.
    assert p*m*A*B==L*A+(1+z)*B
    assert s==B*D*a*a+A*H*b*b
    assert B*J==A*H*b*b*L
    assert B*u*E==s*L
    assert A*u*E*H*b*b==s*J
    assert (s*e-q*q)*J==m*m*D*L*T*T
    assert m*p*s*J==u*E*(z*T+m*(1+u)*H*b*(1+z))
    # T is quadratic. The cubic terms of both products cancel.
    C0=u*q+(m**3*u**3+m**3)/Y
    C1=(m**3+m*m+m)*(1-u*u)/Y
    C2=(m*m+m+1)*(1+u)/Y
    assert T==C0+z*(C1+z*C2)
    return H*b*b*L*E*J*z*B*A
def run(tag='d5_rankExact',N='2100',seed='81235'):
    N=int(N);rng=random.Random(int(seed));t0=time.monotonic()
    ok=generic=0;forced=[0]*7
    def g():return F(rng.randint(-24,25),rng.randint(1,17))
    while ok<N:
        n,m=[1+F(rng.randint(1,10),rng.randint(2,15))for j in range(2)]
        c1,c2,t,gap,z,k=[g() for j in range(6)]
        if ok%7==4:gap=zero
        if ok%7==5:c1=zero
        if ok%7==6:k=zero
        u=(n-1)*(c2*(1-t*c1*(n-1))-c1)
        if not u:continue
        idx=ok%14
        if idx<7:z=[zero,-one,-m,-m*m,u,m*u,m*m*u][idx]
        try:U,V,B,A,s,q,e,p=trace(n,m,c1,c2,t,gap,z,k)
        except ZeroDivisionError:continue
        assert u==U
        piv=identities(u,B,A,s,q,e,p,z,m)
        if piv:generic+=1
        if idx<7:forced[idx]+=1
        ok+=1
    rep=dict(trials=ok,direct_division_generic=generic,zero_last_or_pivot=ok-generic,seed=int(seed),forced=forced,elapsed=time.monotonic()-t0)
    print(rep,flush=True);Path('runs/'+tag+'.json').write_text(json.dumps(rep,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
