"""Commuting compressed multiplications in the off-axis fields."""
from r3_minimal import t,y,Q,s,integrate
from itertools import combinations


basis=[1,t-Q(1,2),y,t**2-t+Q(1,6),(t-Q(2,3))*y,y*y-t/2]
def mats(weight,z):
    def moment(expr):
        pol=s.Poly(expr,t,y)
        a=integrate(expr)
        d=(weight-1)/s.Integer(180)
        a+=d*(pol.coeff_monomial(t**4)+Q(5,2)*pol.coeff_monomial(t**5))
        a+=sum(c*pol.coeff_monomial(t**(5-i)*y**i)for i,c in enumerate(z))/180
        return s.expand(a)
    def mat(scalar):return s.Matrix([[moment(v*w*scalar)for v in basis]for w in basis])
    return mat(1),mat(t),mat(y)


def commute(record,idx=None):
    h,a,b=record
    if idx is not None:h,a,b=[q.extract(idx,idx)for q in (h,a,b)]
    assert h.is_diagonal()
    c=a*h.inv()*b-b*h.inv()*a
    assert c[:3,:].applyfunc(s.expand)==s.zeros(3,len(h.diagonal()))
    return [s.factor(s.expand(c[i,j]).as_numer_denom()[0])for i,j in combinations(range(3,h.rows),2)]


Z=s.symbols('x:6')
def full():
    A=mats(Q(7,3),Z)
    B=mats(Q(2,3),[-v/2**j for j,v in enumerate(Z)])
    return A,B,commute(A)+commute(B)


def reduced():
    a,b,c=Z[:3]
    A=mats(s.S.Zero,[0,0,-Q(1,2),0,a,b])
    assert all(M[:,3]==s.zeros(6,1)for M in A)
    B=mats(Q(5,4),[c,0,Q(1,8),0,-a/16,-b/32])
    return A,B,commute(A,[0,1,2,4,5])+commute(B)


if __name__=='__main__':
    for f in (reduced,full):
        h,a,g=f()
        for v in g:print(v)

