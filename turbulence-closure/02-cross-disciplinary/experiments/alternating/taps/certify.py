"""Exact order, zero stability, scalar and skew-Hermitian radius checks."""
from fractions import Fraction as Q
from math import factorial, lcm
import json

from algebra import (add, cross, decimal_pair, deflate, deriv, flip, isolate, mul,
                     quotient, retest, schur_interval, sign_at, value)
from formulas import METHODS


def moments(method):
    a,b,c=method.exact()
    j=range(len(b))
    def residual(k):
        return 1-sum(u*(-i)**k for i,u in enumerate(a))-sum(
                k*v*(-i)**(k-1) for i,v in enumerate(b))
    def alternating(k):
        return sum((-1)**i*v*(-i)**k for i,v in enumerate(b))
    assert sum(a)==1 and all(residual(k)==0 for k in range(1,5))
    w=method.w
    assert residual(5) and alternating(w) and not any(alternating(k) for k in range(w))
    q0=sum(b)
    pi=1+sum((-1)**k*a[k] for k in j)
    assert pi>0 and q0>0
    assert all(c[i]==-sum(a[i+1:]) for i in range(len(c)))
    return dict(order=4,nyquist=w,alternating_order=min(4,w+1),rho_prime_at_one=str(q0),
                abs_rho_at_minus_one=str(pi),phase5=str(residual(5)/120/q0),
                corrector=str(-alternating(w)/factorial(w)/pi))


def poly(method):
    units=lcm(method.aden,method.bden)
    rho=[units]+[-x*(units//method.aden) for x in method.anum]
    sigma=[0]+[x*(units//method.bden) for x in method.bnum]
    rem=deflate(rho,1)
    assert rem==[units]+[-x*(units//method.aden) for x in method.cnum]
    n=cross(rho,rho)
    d=cross(sigma,sigma)
    p=cross(rho,sigma)
    dfree=d
    for _ in range(method.w):
        dfree=deflate(dfree,-1)
    assert not isolate(dfree) and value(dfree,0)>0
    q=p
    for _ in range(3):
        q=deflate(q,1)
    for _ in range((method.w+1)//2):
        q=deflate(q,-1)
    assert value(q,1)>0 and value(q,-1)!=0 and q[0]
    return rem,n,d,p,q


def extrema(a,b,lo=Q(-1),hi=Q(1)):
    derivative=add(mul(deriv(a),b),mul(a,deriv(b)),-1)
    assert derivative!=[0]
    for endpoint in (-1,1):
        while not value(derivative,endpoint):
            derivative=deflate(derivative,endpoint)
    return isolate(derivative,lo,hi)


def scalar(n,d,q):
    roots=isolate(q)
    assert roots
    rows=[]
    values=[]
    for root in roots:
        interval=quotient(n,d,root)
        assert interval[0]>0
        rows.append(dict(cos=decimal_pair(*root),nu=decimal_pair(*interval,square=True)))
        values.append(interval)
    return rows,roots,values


def mixed(n,d,p,q,roots,crossings):
    # x >= 0, W_min^2 = [P(x)N(-x)-P(-x)N(x)]/[P(x)D(-x)-P(-x)D(x)].
    edges=sorted([(-r,-l) if r<0 else (l,r) for l,r in roots])
    if value(q,-1)<0:
        # Separate asymptotic argument for cancel.
        return dict(radius=["0","0"],reason="negative near minus one")
    borders=[(Q(0),Q(0))]+edges+[(Q(1),Q(1))]
    assert all(r<u for (l,r),(u,v) in zip(borders,borders[1:]))
    num=add(mul(p,flip(n)),mul(flip(p),n),-1)
    den=add(mul(p,flip(d)),mul(flip(p),d),-1)
    intervals=[]
    candidates=list(crossings)
    for (l,r),(u,v) in zip(borders,borders[1:]):
        t=(r+u)/2
        if sign_at(p,t)*sign_at(p,-t)>0:
            continue
        assert 0<l and v<1 and not isolate(den,l,v)
        critical=extrema(num,den,l,v)
        assert all(r<lo<=hi<u for lo,hi in critical)
        out=[]
        for lo,hi in critical:
            result=quotient(num,den,(lo,hi))
            candidates.append(result)
            out.append(dict(cos=decimal_pair(lo,hi),nu=decimal_pair(*result,square=True)))
        intervals.append(dict(lo=decimal_pair(l,r),hi=decimal_pair(u,v),stationary=out))
    return dict(radius=decimal_pair(*min_interval(candidates),square=True),
                opposite_intervals=intervals)


def min_interval(values):
    return min(x for x,_ in values),min(y for _,y in values)


def increment(rem,d):
    # Increment/F = sigma/(rho/(z-1)). Exact maximum on the circle.
    z=cross(rem,rem)
    critical=extrema(d,z)
    candidates=[quotient(d,z,pair) for pair in critical+[(Q(-1),)*2,(Q(1),)*2]]
    return decimal_pair(max(l for l,r in candidates),max(r for l,r in candidates),square=True)


def history(method,block=384):
    """Exact norm of powers of the transposed history at zero RHS."""
    c=method.cnum
    s=len(c)
    d=method.aden
    a=[[int(i==j) for j in range(s)] for i in range(s)]
    scale=1
    total=peak=0
    for _ in range(block):
        norm=max(sum(abs(x) for x in row) for row in a)
        total=(total+norm)*d
        peak=max(peak,norm)*d
        a=[[c[i]*a[0][j]+(d*a[i+1][j] if i+1<s else 0) for j in range(s)]
           for i in range(s)]
        scale*=d
    tail=max(sum(abs(x) for x in row) for row in a)
    assert tail<scale
    total_lo=Q(total,scale)
    total_hi=Q(total,scale-tail)
    peak=Q(peak,scale)
    return dict(block=block,peak=decimal_pair(peak,peak),
                sum=decimal_pair(total_lo,total_hi,scale=10**5))


def certificate(method):
    info=moments(method)
    rem,n,d,p,q=poly(method)
    info["schur_radius"]=schur_interval(rem)
    rows,roots,values=scalar(n,d,q)
    info.update(reduced_crossing=q,scalar_intersections=rows,
                scalar_radius=decimal_pair(*min_interval(values),square=True),
                skew=mixed(n,d,p,q,roots,values),
                gain_increment=increment(rem,d),history=history(method))
    return info


def check():
    retest()
    data={key:certificate(method) for key,method in METHODS.items()}
    # Lost tap and missing unit-circle root must fail.
    from dataclasses import replace
    m=METHODS["double6"]
    lost=replace(m,bnum=m.bnum[:-1]+(0,))
    try:
        certificate(lost)
    except AssertionError:
        pass
    else:
        raise AssertionError("mutation was not detected")
    return data


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(check(),indent=2))
