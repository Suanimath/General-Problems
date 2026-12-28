"""Exact inversion for four independent aberration targets.

In units f_d=1, prescribe the momenta x in the first glass and z in the
last one. Solve one scalar polynomial for momentum y in the gap. Use
paraxial heights to restore all curvatures and thicknesses, with signs.
"""
from r3_moments import *
from r3_transport import source
import sympy as sp
from math import comb


def det(a,b):return a[0]*b[1]-a[1]*b[0]
def mul(k,a):return tuple(k*z for z in a)
def plus(*a):return tuple(sum(v)for v in zip(*a))


def forms(n,m,q,x,y,z):
    # Per-surface spherical, coma and chromatic factors. No heights needed.
    one=n*0+1
    g=[one,n,one,m,one];p=[0,x,y,z,-one]
    v=[];r=0
    for j in range(4):
        a,b=g[j:j+2];u,w=p[j:j+2]
        A=(b*u-a*w)/(b-a)
        d=w/(b*b)-u/(a*a)
        k=(one if j<2 else q)*(u/a-w/b)
        v.append((k,A*A*d))
        r+=A*d
    return v,r


def direct(n,m,q,angles,height):
    x,y,z=angles
    one=n*0+1
    pos=[one,*height]
    chief=[one*0]
    for j,p in enumerate(angles):
        chief.append((pos[j+1]*chief[-1]+(pos[j+1]-pos[j])/p)/pos[j])
    v,r=forms(n,m,q,x,y,z)
    axial=plus(*(mul(a,k)for a,k in zip(pos,v)))
    field=plus(*(mul(a,k)for a,k in zip(chief,v)),(0,r))
    return axial,field


def section(n,m,q,x,y,z,axial,field):
    (O,L,N,W),small=forms(n,m,q,x,y,z)
    K=plus(axial,mul(-1,O))
    H=plus(field,(0,-small),mul(1/x,plus(L,mul(-1,K))),mul(1/z,plus(N,W)))
    a=det(K,H);b=det(H,W)
    # Cleared denominator y. The original compatibility equation is
    # [H,W] ([K,H] + (1/y-1/x)[K,L]) - (1/z-1/y)[N,W][K,H]=0.
    eq=b*(y*a+(1-y/x)*det(K,L))+(1-y/z)*det(N,W)*a
    return eq,(K,L,N,W,H)


def recover(n,m,q,x,y,z,axial,field):
    _,(K,L,N,W,H)=section(n,m,q,x,y,z,axial,field)
    D=det(L,H)
    # H = lambda * (N + A/b W); K - a L is parallel to H.
    scale=det(L,K)/D
    a=det(K,H)/D
    b=scale*det(H,W)/det(N,W)
    A=scale*det(N,H)/det(N,W)
    return a,b,A


def geometry(n,m,x,y,z,a,b,A):
    c=[x/(1-n),(x-y)/((1-n)*a),(y-z)/((m-1)*b),(z+1)/((1-m)*A)]
    t=[n*(a-1)/x,(b-a)/y,m*(A-b)/z]
    return c,t


def rational(key):
    c,t,g=data(key)
    c=[Q(v) for v in c]
    t=[Q(v) for v in t]
    f,d,C=map(Q,g[0])
    a,b,c2=map(Q,g[1])
    q=(d-1)*(a-c2)/((f-C)*(b-1))
    _,_,_,_,h,v=surfaces(c,t,d,b)
    U=-1/v[-1][0]
    cc=[k*U for k in c];tt=[t[j]/U for j in range(3)]
    args=(d,b,q)
    mom=tuple(U*k[0]for k in v[1:4])
    h=tuple(w[0]for w in h[1:])
    assert geometry(d,b,*mom,*h)==(cc,tt)
    return args,mom,h,U,cc,tt


def check(key):
    (n,m,q),(x,y,z),h,f,c,t=rational(key)
    axial,field=direct(n,m,q,(x,y,z),h)
    A,w,P,shifts,r,p=surfaces(c,t,n,m)
    M=A.T@(w[:,None]*A)
    assert (axial[1],field[1])==(M[0,0],M[0,1])
    s,_=source(key)
    g=data(key)[2]
    scale=(float(n)-1.)/(g[0,0]-g[0,2])
    assert abs(s[5]*float(f)*scale-float(axial[0]))<1.e-11
    assert abs(s[6]*scale-float(field[0]))<1.e-11
    eq,chart=section(n,m,q,x,y,z,axial,field)
    assert eq==0
    assert recover(n,m,q,x,y,z,axial,field)==h
    K,L,N,W,H=chart
    a,b,B=h
    assert H==mul((1/y-1/x)*b/a+1/z-1/y,plus(N,mul(B/b,W)))
    return (n,m,q),(x,y,z),h,(axial,field)


def poly(n,m,q,x,z,targets):
    y=sp.symbols('y')
    v=section(n,m,q,x,y,z,*targets)[0]
    return sp.Poly(v,y,domain='QQ')


def roots(label,ref,angles,mom,h,targets):
    n,m,q=ref;x,y0,z=angles
    P=poly(n,m,q,x,z,targets)
    if label=='exact':assert P.eval(sp.Rational(y0))==0
    boxes=sp.polys.polytools.intervals(P,eps=sp.Rational(1,10**21))
    out=[]
    for (l,r),mult in boxes:
        y=(Q(l)+Q(r))/2
        try:
            v=recover(n,m,q,x,y,z,*targets)
            c,t=geometry(n,m,x,y,z,*v)
            d=direct(n,m,q,(x,y,z),v)
            err=max(abs(float(a-b))for a,b in zip(sum(d,()),sum(targets,())))
            phys=min(t)>0 and min(v)>0 and (q-1)*y<0
            out.append(dict(moment=float(y),multiplicity=mult,height=list(map(float,v)),
                    geometry=list(map(float,c+t)),positive=bool(phys),error=err))
        except ZeroDivisionError:
            out.append(dict(moment=float(y),multiplicity=mult,singular=True))
    if label=='exact':
        assert any(abs(t['moment']-float(y0))<1.e-12 and t.get('positive')for t in out)
    return dict(degree=P.degree(),roots=out)


def run():
    samples=[];exact=0
    for row in json.loads(Path('runs/r3moments.json').read_text()):
        key=row['key']
        ref,angles,h,targets=check(key)
        cases={}
        for mode,goal in [('exact',targets),('zero',((Q(0),Q(0)),(Q(0),Q(0))))]:
            cases[mode]=roots(mode,ref,angles,angles,h,goal)
        pair=lambda v:[float(v) for v in v]
        samples.append(dict(key=key,indices=pair(ref),momenta=pair(angles),height=pair(h),
             targets=[pair(v)for v in targets],**cases))
        print(key,'roots',[ (s['degree'],len(s['roots']),sum(bool(r.get('positive'))for r in s['roots']))for s in cases.values()])
    rng=np.random.default_rng(70013)
    for _ in range(1000):
        n,m,q=[Q(int(s),1000)for s in rng.integers(1401,2161,3)]
        x,y,z,a,b,A=[Q(int(v),1000)for v in rng.integers(-3900,3901,6)]
        if not all((x,y,z,a,b,A)):continue
        t=direct(n,m,q,(x,y,z),(a,b,A))
        eq,chart=section(n,m,q,x,y,z,*t)
        assert eq==0
        try:assert recover(n,m,q,x,y,z,*t)==(a,b,A)
        except ZeroDivisionError:continue
        exact+=1
    print(exact,'exact rational inversions')
    Path('runs/r3targets.json').write_text(json.dumps(dict(exact=exact,fixtures=samples),indent=2)+'\n')


if __name__=='__main__':run()
