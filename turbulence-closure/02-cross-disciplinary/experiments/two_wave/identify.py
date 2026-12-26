"""Four-node scalar identification, exact rational inputs."""
from fractions import Fraction as F

from mpmath import mp

from waves import sqrt_floor


def real(x):
    return mp.mpf(x.numerator)/x.denominator


def four(x, y, uncertainty=F(0)):
    """Sharp minimax error for this sample, plus the Loewner lower bounds.

    Require x[0]=0 and check sufficient inequalities rather than assume the
    alternation has a positive-pole interpolant. All branch tests are exact.
    """
    assert len(x) == len(y) == 4 and x[0] == 0 and x[0] < x[1] < x[2] < x[3]

    def slope(i, j):
        return (y[i]-y[j])/(x[j]-x[i])

    l02, l03, l12, l13 = slope(0, 2), slope(0, 3), slope(1, 2), slope(1, 3)
    det = l02*l13-l03*l12
    delta = x[2]-x[1]
    norm2 = l02*l02+l03*l03+l12*l12+l13*l13
    top = mp.sqrt((real(norm2)+mp.sqrt(real(norm2**2-4*det**2)))/2)
    bottom = real(det)/top
    # y'=(y0-e,y1+e,y2-e,y3+e). The new determinant is det-b*e+c*e**2.
    b = 2*(l03/delta-l12/(x[3]-x[0]))
    c = 4/((x[3]-x[0])*delta)
    disc = b*b-4*c*det
    assert b > 0 and c > 0 and det > 0 and disc > 0
    s = sqrt_floor(disc, 70)
    lo, hi = (b-s-F(1, 10**70))/(2*c), (b-s)/(2*c)
    assert 0 < lo < hi and det-b*lo+c*lo**2 >= 0 >= det-b*hi+c*hi**2
    # s01(e)>s12(e)>0 ensures a>0. L'02=L02>s12 fixes y'3 uniquely.
    assert slope(0, 1)-2*hi/x[1] > l12+2*hi/delta > l12 > 0
    assert l02 > l12+2*hi/delta
    e = (lo+hi)/2
    s01, s12 = slope(0, 1)-2*e/x[1], l12+2*e/delta
    a = x[2]*s12/(s01-s12)
    d = s01*a*(x[1]+a)
    direct = y[0]-e-d/a
    assert abs(y[3]-(direct+d/(x[3]+a))+e) < F(1, 10**60)
    # Values rounded for display are separate from the guaranteed interval.
    scale = 10**48
    lower, upper = (lo-uncertainty)*scale, (hi+uncertainty)*scale
    return dict(L02=l02, L03=l03, L12=l12, L13=l13, determinant=det,
                sigma_min=bottom, I2=real(delta)*bottom/4,
                I2_weak=real(delta*det)/(4*mp.sqrt(real(norm2))),
                pole_a=a, residue_d=d, direct_c=direct, minimax=e,
                lower48=lower//1, upper48=-((-upper)//1))
