"""Exact growing scalar and 2x2 skew-Hermitian two-phase examples."""
from fractions import Fraction as Q
import json

from algebra import decimal_pair
from formulas import METHODS


def product(a,b):
    x,y=a
    u,v=b
    return x*u-y*v,x*v+y*u


def transfer(method,z):
    def evaluate(poly):
        a,b=0,0
        for u in poly:
            a,b=product((a,b),z)
            a+=u
        return a,b
    a,b,_=method.exact()
    p=evaluate([1]+[-x for x in a])
    u,v=evaluate(b)
    return tuple(x/(u*u+v*v) for x in product(p,(u,-v)))


def pair(method,t,growth):
    z=((1+growth)*(1-t*t)/(1+t*t), (1+growth)*2*t/(1+t*t))
    assert z[0]**2+z[1]**2==(1+growth)**2
    p,u=transfer(method,z)
    q,v=transfer(method,(-z[0],-z[1]))
    assert p*q<0 and growth>0
    return p,u,q,v


def scalar(t,growth):
    p,u,q,v=pair(METHODS["cancel"],t,growth)
    a=(p*v+q*u)/(p+q)
    b2=-p*q*(1+((u-v)/(p+q))**2)
    assert b2>0
    assert product((p,u-a),(q,v-a))==(-b2,0)
    return dict(t=str(t),growth_per_half_step=str(growth),
                a=decimal_pair(a,a),b=decimal_pair(b2,b2,square=True))


def two_by_two(key,t,growth):
    p,u,q,v=pair(METHODS[key],t,growth)
    x=q/(q-p)
    y=p/(p-q)
    assert x>0 and y>0 and x+y==1
    # U=diag(a,-a). V12=sqrt(x*y)*(b_re+i*b_im), V21=conj(V12).
    a=x*u-y*v
    b_re=u+v
    b_im=q-p
    # M = U+V maps (sqrt(x),sqrt(y)) to (-i*R+ sqrt(x),-i*R- sqrt(y)).
    assert (a+y*b_re,y*b_im)==(u,-p)
    assert (-a+x*b_re,-x*b_im)==(v,-q)
    norm2=a*a+x*y*(b_re*b_re+b_im*b_im)
    assert norm2==x*(u*u+p*p)+y*(v*v+q*q)
    return dict(t=str(t),growth_per_half_step=str(growth),U11=decimal_pair(a,a),
                V12_real=decimal_pair(b_re,b_re),V12_imag=decimal_pair(b_im,b_im),
                V12_factor=decimal_pair(x*y,x*y,square=True),
                norm=decimal_pair(norm2,norm2,square=True))


def check():
    return dict(cancel=[scalar(Q(1,d),Q(1,d**6)) for d in (5,10,20,100)],
                double6=two_by_two("double6",Q(2892,7519),Q(1,2**32)),
                triple7=two_by_two("triple7",Q(1604,4837),Q(1,2**32)),
                low9=two_by_two("low9",Q(3865,9293),Q(1,2**32)))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(check(),indent=2))
