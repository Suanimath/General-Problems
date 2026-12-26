"""Exact two-phase margin when the phases are close to one another.

Unit-circle lower bound uses rational parametrization and subdivision. The
upper bound uses an explicit growing example at radius 1+2**(-43).
"""
from fractions import Fraction as Q
from math import comb, lcm
import json

from algebra import add, mul, decimal_pair, transform, trim
from certify import certificate
from formulas import METHODS
from witness import pair


BUDGET=Q(18,25)
# Rational frequencies and lower trial budgets for the small phase difference.
# Neither is trusted: each is checked before it can contribute to the result.
TEST={
    "double6":(Q(15706,96885),Q(12227845,10**10)),
    "triple7":(Q(10119,49717),Q(97535172,10**10)),
    "low9":(Q(5531,33859),Q(9310109,10**10)),
}


def phase(method,sign):
    """Return P, C, J, N at sign*(1+it)/(1-it) after clearing denominators."""
    s=method.steps
    den=lcm(method.aden,method.bden)
    rho=[den]+[-x*(den//method.aden) for x in method.anum]
    sig=[0]+[x*(den//method.bden) for x in method.bnum]
    def component(a):
        poly=[0]
        for j,c in enumerate(a):
            b=mul([comb(s-j,k) for k in range(s-j+1)],
                  [(-1)**k*comb(j,k) for k in range(j+1)])
            poly=add(poly,b,c*sign**(s-j))
        # poly(i*t), with t real
        re=[v*(-1)**(i//2) if i%2==0 else 0 for i,v in enumerate(poly)]
        im=[v*(-1)**(i//2) if i%2==1 else 0 for i,v in enumerate(poly)]
        return trim(re),trim(im)
    x,y=component(rho)
    u,v=component(sig)
    return (add(mul(x,u),mul(y,v)),add(mul(y,u),mul(x,v),-1),
            add(mul(u,u),mul(v,v)),add(mul(x,x),mul(y,y)))


def scaled(a,k):
    return trim([x*k for x in a])


def half(coeffs):
    """de Casteljau subdivision at 1/2. Each new list is scaled by 2**n."""
    n=len(coeffs)-1
    row=coeffs
    first,last=[],[]
    for i in range(n+1):
        first.append(row[0]<<(n-i))
        last.append(row[-1]<<(n-i))
        row=[x+y for x,y in zip(row,row[1:])]
    return first,list(reversed(last))


def bernstein(a):
    """Integer multiple of the Bernstein coefficients of a on [0,1]."""
    n=len(a)-1
    row,_=transform(a,Q(0),Q(1))
    weights=[comb(n,i) for i in range(n+1)]
    d=lcm(*weights)
    return [x*(d//w) for x,w in zip(row,weights)]


def lower(method,c,vmax):
    """On every leaf one exact inequality rules out a smaller perturbation."""
    p,u,d,n=phase(method,1)
    q,v,e,m=phase(method,-1)
    h=scaled(mul(p,q),-1)
    j=mul(d,e)
    t=add(mul(p,e),mul(q,d),-1)
    num=add(mul(p,m),mul(q,n),-1)
    b,a=c.numerator,c.denominator
    l,r=vmax.numerator,vmax.denominator
    # (W-c^2) times the square of its denominator (times a^2).
    cost=mul(t,add(scaled(num,a*a),t,-b*b))
    # k - vmax^2, multiplied by a positive denominator.
    small=add(scaled(h,r*r),j,-l*l)
    polys=[scaled(h,-1),cost,small]
    for sign in (1,-1):
        f=add(scaled(d,b),u,-sign*a)
        g=add(scaled(e,b),v,-sign*a)
        extreme=add(scaled(h,a*a),mul(f,g),-1)
        norm1=add(add(scaled(n,a*a),u,-2*sign*b*a),d,b*b)
        norm2=add(add(scaled(m,a*a),v,-2*sign*b*a),e,b*b)
        mixed=add(mul(p,g),mul(q,f),-1)
        # h * norm1 * norm2 / (a^2 * mixed^2) >= vmax^2
        step=add(scaled(mul(h,mul(norm1,norm2)),r*r),mul(mixed,mixed),-l*l*a*a)
        polys.extend((extreme,step))
    counts=[0]*5
    depth_max=0
    def visit(rows,depth):
        nonlocal depth_max
        if depth>72:
            raise ArithmeticError("inconclusive subdivision")
        depth_max=max(depth_max,depth)
        checks=(min(rows[0])>=0,min(rows[1])>0,min(rows[2])>=0,
                min(rows[3])>=0 and min(rows[4])>=0,
                min(rows[5])>=0 and min(rows[6])>=0)
        if any(checks):
            counts[checks.index(True)]+=1
            return
        child=[half(x) for x in rows]
        for branch in range(2):
            visit([x[branch] for x in child],depth+1)
    visit([bernstein(poly) for poly in polys],0)
    return dict(subintervals=sum(counts),max_depth=depth_max,leaves=counts)


def upper(method,c,t):
    growth=Q(1,2**43)
    p,u,q,v=pair(method,t,growth)
    assert p>0 and q<0
    k=-p*q
    cap=c-Q(1,10**10)
    def trial(eps):
        f,g=cap-eps*u,cap-eps*v
        assert p*g-q*f>0
        return (k-f*g)/(p*g-q*f)
    x=trial(1)
    assert x>0 and x<=-trial(-1)
    # V[0,1] = sqrt(k)*(x-i), diagonal U=(u0,u1).
    u0=u-p*x
    u1=v+q*x
    norm2=k*(1+x*x)
    assert abs(u0)<cap and abs(u1)<cap
    assert (cap-u0)*(cap-u1)==norm2
    assert (cap+u0)*(cap+u1)>=norm2
    assert u0+p*x==u and u1-q*x==v
    return norm2,dict(t=str(t),growth=str(growth),max_phase_norm=str(cap),
                      U11=decimal_pair(u0,u0,10**18),U22=decimal_pair(u1,u1,10**18),
                      V12_real=decimal_pair(k*x*x,k*x*x,10**18,square=True),
                      minus_V12_imag=decimal_pair(k,k,10**18,square=True))


def check():
    data={}
    for name,(t,minimal) in TEST.items():
        method=METHODS[name]
        info=certificate(method)
        assert Q(info["scalar_radius"][0])>BUDGET and method.w>=2
        bound=lower(method,BUDGET,minimal)
        u2,example=upper(method,BUDGET,t)
        assert minimal**2<=u2<(minimal+Q(2,10**10))**2
        data[name]=dict(norm_V=decimal_pair(minimal**2,u2,square=True),
                        lower=bound,growing_example=example)
    return dict(norm_both_phases=str(BUDGET),methods=data)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(check(),indent=2))
