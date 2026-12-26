"""Exact characteristic-polynomial identity and rational lower bounds."""
import sympy as s


def verify():
    d,c,b,x=s.symbols("d c b x",real=True)
    a=(1+b)/2
    y=s.Matrix([[(1-d)/(1+d),2*s.I*x/(1+d)]])
    X=s.Matrix([[1,0]])
    W=s.Matrix([[0,1]])
    e=c*(X-2*W+y)/2
    A=s.Matrix.vstack(W+a*e,y+(a-1)*e)
    L=1+d
    T=c+(1-a)*c*d+s.I*(2+(a-1)*c)*x
    P=c-1+(1-a*c)*d+s.I*a*c*x
    assert s.cancel(s.trace(A)*L-T)==0
    assert s.cancel(A.det()*L-P)==0

    def square(z):
        return z*z.conjugate()

    v=x*x
    assert s.expand(L**2-square(P)-(
        c*(2-c)-a*a*c*c*v+2*d*(1+(1-c)*(1-a*c))+a*c*(2-a*c)*d*d))==0
    F=(L*L-square(P))**2-square(L*T-T.conjugate()*P)
    terms=[
        c*c*(2-c)*v*(b*(2-c)-a*a*(2+b*c)*v),
        c*(2-c)/2*(4*(2-c)**2+((3*b*b+4*b+1)*c*c+4*c*(2-b-b*b)-16)*v),
        (2-c)**2*((3*b+2)*c*c-2*c*(b+1)+4)
          -(2-c)/2*(b*(1+b)**2*c**3-8*c+16)*v,
        c*(b+1)*(2-c)/2*((3*b+1)*c*c-4*c*(b+1)+8),
        a*a*c*c*(2-c)*(2-b*c)]
    assert s.expand(F-sum(vd*d**j for j,vd in enumerate(terms)))==0
    h=s.Rational(1,20)
    f=s.Rational(17,20)
    bounds=[(2-h)-h*f,(2-h)-(2+h)*f,4*(2-h)**2-16*f,
            (2-h)**2*(4-4*h)-(16+4*h**3)*f,8-8*h]
    assert all(p>0 for p in bounds)
    print("identity verified, bounds",bounds)


if __name__=="__main__":
    verify()
