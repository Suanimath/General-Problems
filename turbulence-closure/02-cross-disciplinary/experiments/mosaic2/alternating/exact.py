"""Certificate of order, alternating moment and first imaginary-axis exit."""
from sympy import Symbol, Rational, I, Poly, expand, factor, chebyshevt, limit, exp, cos, sqrt
import json

x=Symbol("x",real=True)
z=Symbol("z")
A=[256,-44,-233,212,14,-205]
B=[0,4622,-921,-1087,4293,-163]


def cross(a,b):
    return factor(sum(v*w*chebyshevt(abs(j-k),x)
                   for j,v in enumerate(a) for k,w in enumerate(b)))


def schur(p):
    """Cohn recursion with rational arithmetic. Test strict stability."""
    steps=[]
    while len(p)>1:
        a,b=p[0],p[-1]
        assert abs(a)>abs(b)
        steps.append(str(Rational(b,a)))
        p=[a*v-b*w for v,w in zip(p[:-1],p[:0:-1],strict=True)]
    return steps


def main():
    rho=Poly.from_list(A,z)
    sig=Poly.from_list(B,z)
    Q,mod=divmod(rho,Poly(z-1,z))
    assert mod.is_zero and rho.eval(-1)!=0 and sig.eval(-1)==0 and sig.diff().eval(-1)!=0
    assert rho.gcd(sig).degree()==0
    ratios=schur(Q.all_coeffs())
    # rho and sigma are shown as unnormalised integer polynomials.
    residual=8*rho.as_expr().subs(z,exp(x))-x*sig.as_expr().subs(z,exp(x))
    t=residual.series(x,0,7).removeO().expand()
    assert all(t.coeff(x,j)==0 for j in range(5)) and t.coeff(x,5)!=0
    g=cross(A,B)
    assert expand(g+16*(x-1)**3*(x+1)*(41728*x+4121))==0
    alpha=-Rational(4121,41728)
    length=64*(cross(A,A)/cross(B,B)).subs(x,alpha)
    # Positive normal velocity into instability when i*lambda increases.
    root=alpha+I*sqrt(1-alpha**2)
    F=8*rho.as_expr()/sig.as_expr()
    h=F.subs(z,root).simplify().as_real_imag()
    assert h[0].simplify()==0 and (h[1]**2-length).simplify()==0
    speed=(I*h[1]/(root*F.diff(z).subs(z,root))).simplify().as_real_imag()[0]
    assert speed>0
    leading=limit(8*g.subs(x,cos(x))/(cross(B,B).subs(x,cos(x))*x**6),x,0)
    assert leading>0
    out=dict(integer_rho=A,integer_sigma=B,schur=ratios,alternating_sum=sig.eval(-1).__int__(),
             residual=str(t),real_part_numerator=str(g),near_zero_real_coefficient=str(leading),
             crossing_cos=str(alpha),radius_squared=str(length),radius=float(sqrt(length)),
             normal_velocity_per_fraction=str(speed))
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    main()
