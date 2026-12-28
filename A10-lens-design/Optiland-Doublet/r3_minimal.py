"""Exact obstruction to any positive seven-node fifth-degree pupil rule.
No assumption on y-reflection. The only support inequality used is t<=1.
"""
from pathlib import Path
import sys,json,math
import sympy as s


t,y=s.symbols('t y')
Q=s.Rational


def integrate(p):
    ans=s.S.Zero
    for (i,j),c in s.Poly(p,t,y).terms():
        if j%2==0:ans+=c*Q(math.comb(j,j//2),2**j*(i+j//2+1))
    return ans


def compressed(basis):
    def matrix(z):
        return s.Matrix([[integrate(z*i*j)for j in basis]for i in basis])
    H=matrix(1);A=matrix(t);B=matrix(y)
    assert H.is_diagonal() and min(H.diagonal())>0
    return H,A,B,A*H.inv()*B-B*H.inv()*A


def rows(A):return [[str(t)for t in r]for r in A.tolist()]


def run(tag='r3minimal'):
    p=[1,t-Q(1,2),y,t**2-t+Q(1,6),(t-Q(2,3))*y,y*y-t/2]
    h,a,b,c=compressed(p[:3])
    assert c[1,2]==Q(1,72) and c.rank()==2
    H,A,B,C=compressed(p)
    assert H==s.diag(1,Q(1,12),Q(1,4),Q(1,180),Q(1,72),Q(1,24))
    assert C.rank()==2 and C[3,4]==Q(1,1200) and C[4,5]==Q(1,640)
    assert C[3,5]==0 and C[:3,:]==s.zeros(3,6)
    F=H.inv()
    # Dimension seven leaves exactly one new row. Its cross column
    # must be in the image of C. C=v*u'-u*v' fixes the orientation.
    R=C[4,5]/C[3,4]
    assert R==Q(15,8)
    u3,u4,v3,v4,a0,b0=s.symbols('u3 u4 v3 v4 a b',real=True)
    u=s.Matrix([0,0,0,u3,u4,-R*u3]);v=s.Matrix([0,0,0,v3,v4,-R*v3])
    n=s.Matrix([0,0,0,R,0,1])
    assert C*n==s.zeros(6,1) and (n.T*u)[0]==(n.T*v)[0]==0
    q=A*F*v-B*F*u+b0*u-a0*v
    assert q[1]==v3-u4 and s.expand(q[2]-v4-R*u3)==0
    h=s.expand((n.T*q)[0].subs(v3,u4))
    assert h==-Q(35,32)*u4
    U=u.subs({u4:0,u3:-1/R})
    V=v.subs({v3:0,v4:1})
    # Normalize by u5=v4 !=0. This replaces sign and square root by k.
    k=C[4,5]
    assert k*(V*U.T-U*V.T)==C
    z=A*F*V-B*F*U+b0*U-a0*V
    sol=s.solve(z,[a0,b0],dict=True)
    assert sol==[{a0:Q(43,60),b0:0}]
    a,b=sol[0][a0],sol[0][b0]
    S=H-A
    assert all(S[:i,:i].det()>0 for i in range(1,7))
    j=(U.T*S.inv()*U)[0]*k
    rest=1-a-j
    assert j==Q(5,12) and rest==-Q(2,15)
    # Also reconstruct the two multiplication operators. They really
    # commute, but the implied measure is supported beyond t=1.
    def add(M,u,d):return M.row_join(u).col_join(u.T.row_join(s.Matrix([[d]])))
    J=H.diag(*H.diagonal(),k)
    T=add(A,U*k,a*k);Y=add(B,V*k,b*k)
    assert T*J.inv()*Y==Y*J.inv()*T
    assert (J-T).det()==S.det()*k*rest<0
    report=dict(basis=list(map(str,p)),degree_three_commutator=rows(c),degree_five_commutator=rows(C),
          H=rows(H),A=rows(A),B=rows(B),ratio=str(R),conditions=[str(q[1]),str(q[2]),str(h)],
          u_direction=rows(U.T),v_direction=rows(V.T),mass=str(k),a=str(a),b=str(b),term=str(j),
          schur=str(rest),minor=str((J-T).det()),minimum_nodes=[4,8])
    print('rank',c.rank(),C.rank(),'u5^2',k,'last',a,b,'Schur',rest,'determinant',(J-T).det())
    Path('runs/'+tag+'.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

