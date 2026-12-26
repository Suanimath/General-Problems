"""Exact checks for the angular obstructions in RADIAL.md."""
from fractions import Fraction as F
from math import factorial

def target(x, y, t, d):
    return (x-y)*sum(F((-2*t)**j,factorial(j)) for j in range(d+1))


def harmonics(x, y, t):
    v = x*y
    u = [0,1]
    while len(u) <= 5:
        u.append(2*t*u[-1]-v*u[-2])
    return u


def pair(j, f, x, y, t):
    u = harmonics(x,y,t)
    a = lambda r: r*r*u[j]+2*r*u[j+1]+u[j+2]
    return f(y,x)*a(y)-f(x,y)*a(x)


def coeff(poly):
    """Coefficients through degree four, using integer evaluations."""
    q0 = poly(0)
    a, b = [(poly(i)-poly(-i))/(2*i) for i in (1,2)]
    c, d = [(poly(i)+poly(-i)-2*q0)/(2*i*i) for i in (1,2)]
    out = [q0, (4*a-b)/3, (4*c-d)/3, (b-a)/3, (d-c)/3]
    assert sum(t*3**i for i,t in enumerate(out)) == poly(3)
    return out


def determinant(f):
    return f(1,3)*f(2,4)-f(2,3)*f(1,4)


def verify():
    s4 = lambda x,y: -(1+2*y+y**2*F(1,2)+x*y)/2
    s6 = lambda x,y: s4(x,y)-F(1,2)*x*y*y
    h4 = lambda x,y: 1+(x+y)*F(1,2)+x*y
    w2 = lambda x,y: -F(1,4)-F(y,6)
    w1 = lambda x,y: F(1+y,2)
    exceptional_a = lambda x,y: F(1,2*x*y)-F(y,6)
    exceptional_b = lambda x,y: F(1,2)+F(1,2)*y+F(y*y,6)+F(x*y,4)
    minors = [determinant(f) for f in (s4,s6,h4,exceptional_a,exceptional_b)]
    assert all(minors)
    checks = 0
    for x in map(F, range(1,7)):
        for y in map(F, range(7,13)):
            for t in map(F,range(-2,3)):
                a = pair(2,lambda x,y:-F(1,4),x,y,t)+pair(0,s4,x,y,t)
                b = pair(1,w1,x,y,t)+(x-y)*h4(x,y)
                c = pair(2,w2,x,y,t)+pair(0,s6,x,y,t)
                assert a == b == target(x,y,t,2) and c == target(x,y,t,3)
                u = harmonics(x,y,t)
                assert c == (x-y)*((1+x*y/2)*u[1]-(1+x*y/3)*u[2]+u[3]/2-u[4]/6)
                checks += 1
            # W3 constant with a W1 correction: the linear coefficient
            # divided by (x-y) is xy-4b, here b=0.
            cubic = lambda t: (pair(3,lambda x,y:F(1,12),x,y,t)
                           + pair(1,lambda x,y:y/2+y*y/12,x,y,t))/(x-y)
            assert coeff(cubic)[1:] == [x*y, 2, -F(4,3), 0]
            ca = coeff(lambda t: (pair(2,exceptional_a,x,y,t)-target(x,y,t,3))/(x-y))
            assert ca[0] == ca[3] == ca[4] == 0
            # Use scalar coefficients 0 + |k|^2 and 2 + |k|^2. The determinant
            # is independent of the correction linear in y.
            for constant in (0,2):
                def wb(a,b):
                    return exceptional_b(a,b)+constant*b/6
                assert determinant(wb) == minors[-1]
                cb = coeff(lambda t: ((pair(1,wb,x,y,t)-target(x,y,t,3))/(x-y)
                                    -(x+y+2*t+constant)*harmonics(x,y,t)[3]/6))
                assert cb[1:] == [0,0,0,0]
    return dict(polynomial_cases=checks, nonzero_minors=[str(v) for v in minors])


if __name__ == "__main__":
    print(verify())
