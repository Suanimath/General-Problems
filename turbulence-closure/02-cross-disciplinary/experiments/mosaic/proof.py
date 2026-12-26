"""Exact checks on scalar propagation; run with a Python containing SymPy."""
import sympy as sy

z,x=sy.symbols("z x")
R=sy.Rational


def real_product(a,b):
    # On |z|=1 and x=Re(z), Re(z^i conj(z)^j)=T_{|i-j|}(x).
    return sy.factor(sum(u*v*sy.chebyshevt(abs(i-j),x)
           for (i,),u in sy.Poly(a,z).terms() for (j,),v in sy.Poly(b,z).terms()))


def main():
    rho=(z-1)*(z+R(7,8))*(z**2-z+R(3,4))
    sig=(583*z**3-707*z**2+517*z-33)/256
    assert sy.expand(rho)==z**4-R(9,8)*z**3+R(25,32)*z-R(21,32)
    assert sy.gcd(rho,sig)==1
    quotient=sy.series((rho/sig).subs(z,sy.exp(x)),x,0,7).removeO()
    assert quotient==x+R(511,2160)*x**5-R(2959,32400)*x**6
    re=real_product(rho,sig)
    assert sy.expand(re-11*(1-x)**3*(192*x+77)/2048)==0
    top=real_product(rho,rho)
    bottom=real_product(sig,sig)
    edge=(top/bottom).subs(x,-R(77,192))
    assert edge==R(6214976,13687875)
    assert R(67,100)**2<edge<R(68,100)**2
    # Increment representation uses the old first difference as a signal.
    taps=z**3-R(1,8)*z**2-R(1,8)*z+R(21,32)
    assert sy.expand(taps*(z-1)-rho)==0
    print("Fourth order. First nonzero imaginary boundary at",sy.sqrt(edge).evalf(16))
    print("Real boundary polynomial",re)


if __name__=="__main__":
    main()
