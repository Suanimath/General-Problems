"""Integers, exact rational interval bounds and Descartes root isolation.

Coefficients are low-to-high except in cross() and schur(), whose inputs
are the high-to-low coefficients of the characteristic polynomials.
"""
from fractions import Fraction as Q
from math import comb, gcd, isqrt, lcm


def trim(a):
    a=list(a)
    while len(a)>1 and not a[-1]:
        a.pop()
    return a


def add(a,b,k=1):
    n=max(len(a),len(b))
    return trim([(a[j] if j<len(a) else 0)+k*(b[j] if j<len(b) else 0)
                 for j in range(n)])


def mul(a,b):
    c=[0]*(len(a)+len(b)-1)
    for i,u in enumerate(a):
        for j,v in enumerate(b):
            c[i+j]+=u*v
    return trim(c)


def flip(a):
    return [x*(-1)**i for i,x in enumerate(a)]


def deriv(a):
    return [i*a[i] for i in range(1,len(a))] or [0]


def value(a,t):
    y=0
    for c in reversed(a):
        y=y*t+c
    return y


def deflate(a,r):
    """Divide by 1-r*x for r in {-1,1}."""
    assert abs(r)==1 and len(a)>1
    c=[a[0]]
    for k in a[1:-1]:
        c.append(k+r*c[-1])
    assert a[-1]==-r*c[-1]
    return trim(c)


def cross(a,b):
    """Real part of a * conjugate(b) on the circle in x = cos(theta)."""
    n=len(a)
    assert n==len(b)
    polys=[[1],[0,1]]
    while len(polys)<n:
        polys.append(add(mul([0,2],polys[-1]),polys[-2],-1))
    total=[0]
    for i,u in enumerate(a):
        for j,v in enumerate(b):
            total=add(total,polys[abs(i-j)],u*v)
    return total


def schur(c,radius=Q(1)):
    """Exact Schur test, True iff all roots are strictly within radius."""
    assert radius>0 and c[0]
    a=[x*radius.numerator**(len(c)-1-j)*radius.denominator**j
       for j,x in enumerate(c)]
    while len(a)>1:
        u,v=a[0],a[-1]
        if abs(u)<=abs(v):
            return False
        a=[u*x-v*y for x,y in zip(a[:-1],a[:0:-1])]
        g=gcd(*a)
        a=[x//g for x in a]
    return True


def schur_interval(c,scale=10**8):
    assert schur(c) and not schur(c,Q(1,scale))
    lo,hi=1,scale
    while hi-lo>1:
        m=(lo+hi)//2
        if schur(c,Q(m,scale)):
            hi=m
        else:
            lo=m
    return decimal_pair(Q(lo,scale),Q(hi,scale),scale=scale)


def transform(a,lo,hi):
    """Integer coefficients of (D*(1+t))^n P((lo+t*hi)/(1+t))."""
    denominator=lcm(lo.denominator,hi.denominator)
    ends=[int(lo*denominator),int(hi*denominator)]
    c=[a[-1]]
    for i,v in enumerate(a[-2::-1],1):
        c=add(mul(c,ends),[comb(i,j) for j in range(i+1)],v*denominator**i)
    c+=[0]*(len(a)-len(c))
    return c,denominator**(len(a)-1)


def sign_at(a,y):
    n,d=y.numerator,y.denominator
    f=a[-1]
    acc=d
    for u in a[-2::-1]:
        f=f*n+acc*u
        acc*=d
    return (f>0)-(f<0)


def isolate(a,lo=Q(-1),hi=Q(1),bits=76):
    """All simple roots in an open interval with non-root endpoints.

    A sign variation count of 0 or 1 is conclusive. Further cases split
    recursively. Failure to separate roots is an error, never acceptance.
    """
    assert lo<hi and sign_at(a,lo) and sign_at(a,hi)
    def visit(l,r,depth):
        if depth>150:
            raise ArithmeticError("cannot separate multiple root")
        row,_=transform(a,l,r)
        nz=[v for v in row if v]
        n=sum(x*y<0 for x,y in zip(nz,nz[1:]))
        if n==0:
            return []
        if n==1:
            left=sign_at(a,l)
            assert left*sign_at(a,r)<0
            while (r-l)*2**bits>1:
                m=(l+r)/2
                s=sign_at(a,m)
                if not s:
                    return [(m,m)]
                if s==left:
                    l=m
                else:
                    r=m
            return [(l,r)]
        m=(l+r)/2
        while not sign_at(a,m):
            m=(l+m)/2
        return visit(l,m,depth+1)+visit(m,r,depth+1)
    return visit(Q(lo),Q(hi),0)


def bounds(a,lo,hi):
    """Convex hull interval from Bernstein coefficients."""
    c,d=transform(a,lo,hi)
    v=[Q(x,d*comb(len(a)-1,j)) for j,x in enumerate(c)]
    return min(v),max(v)


def quotient(a,b,interval):
    l,r=bounds(a,*interval)
    u,v=bounds(b,*interval)
    assert u*v>0
    vals=[i/j for i in (l,r) for j in (u,v)]
    return min(vals),max(vals)


def decimal_pair(lo,hi,scale=10**11,square=False):
    """Outward round a rational interval or its square root."""
    assert hi>=lo
    if square:
        assert lo>=0
        x=isqrt(int(lo*scale**2))
        y=isqrt(int(hi*scale**2))
        y+=int(Q(y,scale)**2<hi)
    else:
        x=(lo*scale).__floor__()
        y=(hi*scale).__ceil__()
    n=len(str(scale))-1
    assert 10**n==scale
    def show(m):
        return ("-" if m<0 else "")+str(abs(m)//scale)+"."+str(abs(m)%scale).zfill(n)
    return [show(x),show(y)]


def retest():
    a=mul(mul([1,-2],[-2,-3]),mul([1,4],[2,-5]))
    pairs=isolate(a)
    assert len(pairs)==4
    for (u,v),z in zip(pairs,(Q(-2,3),Q(-1,4),Q(2,5),Q(1,2))):
        assert u<=z<=v and v-u<=Q(1,2**76)
        assert bounds(a,u,v)[0]<=0<=bounds(a,u,v)[1]
    assert not isolate([2,0,-1])
    assert schur([8,0,2],Q(51,100)) and not schur([8,0,2],Q(1,2))
    assert decimal_pair(Q(-1,3),Q(2,3),100)==["-0.34","0.67"]
    assert decimal_pair(Q(1,4),Q(2),100,square=True)==["0.50","1.42"]
