"""Eliminate the order-seven moment obstruction without solving for the roots.
Only linear algebra, polynomial division, and three Pluecker relations are used.
"""
from r3_border import *


def run(tag='r3direct7'):
    (p,H,A,B,C),(U,V,J,L,R),z,D,q=exterior()
    assert R.rank()==6
    # z0=D13, z1=D23,z2=D24,z3=D34 are the four free Pluecker coordinates.
    assert [D[i,j]for i,j in ((1,3),(2,3),(2,4),(3,4))]==list(z)
    h=H-A;E=h.inv()[6:,6:]
    assert E==s.diag(9800,4200,2400,640)
    assert all(h[:i,:i].det()>0 for i in range(1,11))
    def S(X,i,j):
        assert X[i,j]==1
        Z=X[:,j].row_join(X[i,:].T)
        return (U*Z).T*(J*(V-L)-E*U)*Z
    zero=q[0].subs(z[0],0)
    assert zero.coeff(z[1],2)<0 and s.discriminant(zero,z[1]).coeff(z[3],2)<0
    T=S(D.subs({z[0]:0,z[1]:0,z[2]:1,z[3]:0}),2,4)
    assert T[0,0]==-2700
    _,u,v,x=z
    qq=[p.subs(z[0],1)for p in q]
    # The last equation gives v by substitution. The third then
    # fixes ux and excludes x=0.
    g=v+qq[-1]
    assert s.expand(g+Q(51,14)*u*x-Q(8,7)*x**2)==0
    a=s.expand(qq[2].subs(v,g))
    assert a==Q(5,16)+Q(411,392)*u*x-Q(23293,3920)*x**2
    b=(23293*x*x-1225)/4110
    assert s.cancel(a.subs(u,b/x))==0 and b.subs(x,0)!=0
    Q0=s.expand(s.cancel(x*x*qq[0].subs(u,b/x)))
    P=s.Poly(Q0,x).monic().as_expr()
    assert s.degree(P,x)==4 and P.subs(x,0)!=0
    def rem(e):return s.rem(s.expand(e),P,x)
    invx=s.cancel((P.subs(x,0)-P)/x/P.subs(x,0))
    f=rem(b*invx);g=rem(g.subs(u,f))
    assert rem(f*x-b)==0
    subs={z[0]:1,u:f,v:g}
    assert all(rem(r.subs(subs))==0 for r in q)
    M=S(D.subs(subs),1,3).applyfunc(rem)
    assert M==M.T
    det=rem(M.det())
    assert det==-Q(282240000,137)-Q(10315080000,137)*x*x
    print('zero',T,'normal chart',det)
    info=dict(linear_rank=R.rank(),zero=rows(T),determinant=str(det),eliminant=str(P),
              r=str(f),v=str(g),matrix=rows(M),basis=list(map(str,p)),components=rows(D),relations=list(map(str,q)))
    Path('runs/'+tag+'.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

