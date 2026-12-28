"""At least seven and fifteen rays per wavelength on the three fixed fields."""
from r3_fieldsystem import *
from r3_minimal import rows
from pathlib import Path
import json


def record(label='r3fieldlower'):
    lo,hi,short=reduced()
    x0,x1,x2,x3,x4,x5=Z
    assert s.gcd(short[0],short[3])==1
    assert s.groebner(short,[x0,x1,x2]).polys[0].as_expr()==1
    # Full-rank case. Support 0<=t<=1 for the middle field.
    (h,a,_),(_,_,_),g=full()
    def schur(u):
        assert all(u[:j,:j].det()>0 for j in range(1,4))
        return (180*(u[3:,3:]-u[3:,:3]*u[:3,:3].inv()*u[:3,3:])).applyfunc(s.expand)
    U=schur(a);V=schur(h-a)
    D=U+V
    assert U==s.Matrix([[Q(7,90)+x0,x1,x2-Q(2,3)],[x1,x2+Q(9,8),x3],[x2-Q(2,3),x3,x4+Q(45,8)]])
    assert D==s.diag(Q(7,45),Q(15,8),Q(15,2))
    # If 0<= U <= D then ||D^{-1/2} U D^{-1/2} - I/2|| <= 1/2.
    r1=D[0,0]*D[1,1]/4
    r2=D[0,0]*D[2,2]/4
    r3=D[1,1]*D[2,2]/4
    assert r1==Q(7,96)<Q(11,40)**2 and r2==Q(7,24)<(Q(2,3)-Q(1,8))**2 and r3==Q(15,8)**2
    low,high=Q(1,8),Q(3,4)
    w=540*x0*(x2-2)-540*x1**2+36*x1*x3-36*x2**2+3*x2*x4+54*x2-3*x3**2-2*x4+156
    assert s.expand(w-g[3])==0
    # Use concavity in x2 and the four corners for the bilinear term.
    bound=[156,540*Q(7,90)*(low-2),-540*r1,-36*Q(11,40)*Q(15,8),
         min(54*u-36*u*u for u in (low,high)),min((3*u-2)*v for u in (low,high)for v in (-Q(45,8),Q(15,8))),-3*r3]
    assert sum(bound)>0
    doc=dict(variable='180 * discrepancy of (t - 1/2)^(5-i) y^i in field one',
       schur_low=rows(U),schur_high=rows(V),commutators=list(map(str,g)),enclosures=list(map(str,bound)),
       obstruction=str(sum(bound)),reduced_commutators=list(map(str,short)),gcd='1')
    Path('runs/'+label+'.json').write_text(json.dumps(doc,indent=2)+'\n')
    print('positive obstruction',sum(bound),float(sum(bound)),'gcd',doc['gcd'])


if __name__=='__main__':record()

