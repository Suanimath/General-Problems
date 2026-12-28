"""The four-target inverse without dividing by either glass momentum.
This chart admits collimation inside one or both glass intervals.
"""
from r3_targets import *
from r3_pencil import para


def regular(n,m,q,x,y,z,axial,field):
    (O,L,N,W),small=forms(n,m,q,x,y,z)
    K=plus(axial,mul(-1,O))
    T=plus(field,(0,-small))
    U=plus(mul(x,T),L,mul(-1,K))
    V=plus(mul(z,T),N,W)
    beta=det(U,W)
    k=det(K,V)
    l=det(K,L)
    phi=beta*(y*k+z*l)+det(N,W)*(x*k+(x+z-y)*l)
    return phi,(K,L,N,W,T)


def restore(n,m,q,x,y,z,axial,field):
    _,(K,L,N,W,T)=regular(n,m,q,x,y,z,axial,field)
    U=plus(mul(y,T),L,N)
    d=det(K,W)
    p=det(U,W)
    s=det(K,U)
    E=(d-p)/(x*p-y*d)
    a=1+x*E
    ratio=(d+s)/((y-z)*d)
    b=(d-a*det(L,W))/det(N,W)
    g=(b-a)/y
    F=b*ratio
    A=b+F*z
    return (a,b,A),(n*E,g,m*F)


def controlled(n,m,q,x,y,z,E,gap,F):
    o,l,p,w=forms(n,m,q,x,y,z)[0]
    a=1+x*E
    b=a+y*gap
    h=E+gap*(1+y*E)/a
    A=b+z*F
    H=h+F*(1+z*h)/b
    ax=plus(o,mul(a,l),mul(b,p),mul(A,w))
    field=plus(mul(E,l),mul(h,p),mul(H,w),(0,forms(n,m,q,x,y,z)[1]))
    return ax,field


def check_all():
    sym=sp.symbols('y')
    rng=np.random.default_rng(1150)
    cases=[];total=0
    for mode in range(4):
        done=0
        for j in range(256):
            n,m,q=[Q(int(s),1000)for s in rng.integers(1401,2161,3)]
            x,y,z=[Q(int(s),1000)for s in rng.integers(50,2501,3)]
            if mode%2:x=Q(0)
            if mode//2:z=Q(0)
            E,gap,F=[Q(int(r),5000)for r in rng.integers(10,9000,3)]
            h=(1+x*E,1+x*E+gap*y,1+x*E+gap*y+z*F)
            t=controlled(n,m,q,x,y,z,E,gap,F)
            phi,params=regular(n,m,q,x,y,z,*t)
            assert phi==0
            try:hh,tt=restore(n,m,q,x,y,z,*t)
            except ZeroDivisionError:continue
            assert hh==h and tt==(n*E,gap,m*F)
            if j<3:
                p=sp.Poly(regular(n,m,q,x,sym,z,*t)[0],sym,domain='QQ')
                assert p.degree()<=6 and p.eval(sp.Rational(y))==0
                if mode==0:assert p==poly(n,m,q,x,z,t).mul_ground(x*z)
            done+=1
        cases.append(done)
    for a in json.loads(Path('runs/r3targets.json').read_text())['fixtures']:
        (n,m,q),(x,y,z),h,t=check(a['key'])
        phi,params=regular(n,m,q,x,y,z,*t)
        assert phi==0 and restore(n,m,q,x,y,z,*t)[0]==h
        for t0 in (t,((Q(0),Q(0)),(Q(0),Q(0)))):
            assert poly(n,m,q,x,z,t0).mul_ground(x*z)==sp.Poly(regular(n,m,q,x,sym,z,*t0)[0],sym,domain='QQ')
        total+=1
    print('regular chart exact',cases,'fixtures',total)
    Path('runs/r3regular.json').write_text(json.dumps(dict(exact=cases,fixtures=total),indent=2)+'\n')


if __name__=='__main__':check_all()
