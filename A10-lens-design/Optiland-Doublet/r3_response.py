"""One-dimensional fibre of a specified six-line Gaussian response.
Products used to decide geometry are rational polynomials in U=u/f_d.
Every required sign is checked on the entire real half-line.
"""
from r3_triplet import *
import sympy as sp
from math import comb


def line(n,m,A,F,U):
    # U is normalized rear thickness; F values are normalized powers.
    N=[x-1 for x in n]
    D=[(x-1)/x for x in n]
    B=[a*(x-1)/x for a,x in zip(A,m)]
    rhs=[1-a-U*f/x for a,f,x in zip(A,F,m)]
    G,H,J=lin(N,D,B,rhs)
    V=[U*f+J*(x-1)*a for f,x,a in zip(F,m,A)]
    b=[a+v/x for a,v,x in zip(A,V,m)]
    T=[-(x-1)*a for x,a in zip(m,b)]
    r=[1-a for a in b]
    return G,H,J,det(D,V,T),det(r,V,T),det(D,r,T),det(D,V,r)


def polynomials(n,m,A,F):
    U=sp.symbols('U')
    result=[]
    for a,b,c,d in zip(*(line(n,m,A,F,Q(j)) for j in (-1,0,1,2))):
        p=sp.Poly(sp.Rational(b)+sp.Rational((c-a)/2)*U+sp.Rational((a+c)/2-b)*U**2,U,domain='QQ')
        assert p.eval(2)==d
        result.append(p)
    G,H,J,T,Y,R,S=result
    assert all(q.degree()<=1 for q in result[:3])
    X=sp.Poly(U,U,domain='QQ')
    E=R.exquo(G)
    B=(Y-H*T).exquo(G)
    Z=S.exquo(G)
    C=T*Y+(T-Y)*B
    assert E.degree()<=1 and B.degree()<=2 and Z.degree()<=1
    return X,G,H,J,T,Y,E,B,Z,C


def prescription(polys,u):
    x,G,H,J,T,Y,E,B,Z,C=[Q(a.eval(u))for a in polys]
    return [C/(Y*x*E),B*T/(Y*x*E),Z/(x*E),J/x],x*E*Y**2/(T*C),x*G*E/T,x


def signs(n,m,A,F,f):
    p=polynomials(n,m,A,F)
    U,G,H,J,T,Y,E,B,Z,C=p
    n0,m0=map(sp.Rational,(n[1],m[1]))
    ab=1 if (n[1]-1)*(m[0]-m[2])>(m[1]-1)*(n[0]-n[2]) else -1
    assert sp.gcd(T,E).degree()==0 # inconsistent 2nd system if E=0
    assert sp.gcd(Y,H).degree()==0 # no planar front at any regular U
    assert sp.gcd(T,G).degree()==0 # G cannot vanish together with alpha
    K=sp.Rational(Q(2)/f)
    r=sp.Rational(Q(25,4)/f)
    # g/f = U G E/T, t/f = U E Y^2/(T C)
    b={'G':G,'E':E,'T':T,'C':C,'Y':Y,'t':U*E*Y**2-K*T*C,
        'p':ab*(n0*T-B),
        'q':-ab*(Z-J*E+(m0-1)/m0*Z*J),
        'edge0p':U*E*Y-r*C,'edge0n':U*E*Y+r*C,
        'edge1p':U*E*Y-r*B*T,'edge1n':U*E*Y+r*B*T}
    # For the sign tests all admissible interiors can be treated separately.
    # All strict and non-strict boundaries are also tested by their root indices.
    assert all(not q.is_zero for q in b.values())
    def classify(sig):
        e=sig['E']*sig['T']
        if e==0 or sig['G']*e<0:return 'gap'
        if sig['C']*e<=0 or sig['Y']==0:return 't_sign'
        if sig['p']*sig['E']<=0 or sig['q']*sig['E']<=0:return 'power'
        if sig['t']*sig['T']*sig['C']<0:return 'thickness'
        if sig['edge0p']*sig['edge0n']<=0 or sig['edge1p']*sig['edge1n']<=0:return 'front'
        return 'pass'
    roots=sp.intervals(list(b.values()),eps=sp.Rational(1,10**15),inf=K,strict=True)
    eps=sp.Rational(1,10**15)
    segments=[]
    def sign_at(x,vanish=()):
        return {key:(0 if j in vanish else int(sp.sign(p.eval(x)))) for j,(key,p) in enumerate(b.items())}
    def add(l,r,where,flags):
        state=classify(flags)
        segments.append(dict(range_U=[float(l),float(r) if r is not None else None],kind=where,reason=state))
    x=K
    any_first=False
    for (l,r),vanish in roots:
        assert l>=x
        if l>x:
            if x==K:
                add(K,K,'min',sign_at(K));any_first=True
            add(x,l,'open',sign_at((x+l)/2))
        if x==K and l==K:assert l==r
        flags=sign_at(l,vanish)
        assert flags==sign_at(r,vanish)
        add(l,r,'root',flags)
        x=r
    if not any_first and x==K and not roots:add(K,K,'min',sign_at(K))
    add(x,None,'open',sign_at(x+1))
    cnt={key:sum(1 for r in segments if r['reason']==key)for key in set(row['reason']for row in segments)}
    return p,dict(nonzero_gcd_checks=3,root_brackets=len(roots),segments=segments,counts=cnt)


def origin():
    d,c,t,g,u,n,m=readopt(Path('models/r3focus.report.json'))
    A,F=check((c,t,g,u),n,m)
    f=1/F[1]
    return [x*f for x in c],t/f,g/f,u/f,n,m,A,[x*f for x in F],f


def target(a=Q(1)):
    c,t,g,u,n,m,A,F,f=origin()
    data=json.loads(Path('runs/r3field.json').read_text())[0]
    B=data['target_BFL_mm'];E=data['target_efl_mm']
    # Use rounded corrections as exact data, with d-line power kept identical.
    v=[f/Q(x)if j!=1 else Q(1)for j,x in enumerate(E)]
    h=[Q(x)/f*z for x,z in zip(B,v)]
    return n,m,[q+a*(x-q)for q,x in zip(A,h)],[q+a*(x-q)for q,x in zip(F,v)],f


def run():
    c,t,g,u,n,m,A,F,f=origin()
    doc={}
    for k,r in [('actual',Q(0)),('projected',Q(1))]:
        n,m,A,F,f=target(r)
        p,d=signs(n,m,A,F,f)
        geom=prescription(p,u)
        if not r:assert geom==(c,t,g,u)
        calc=check(geom,n,m)
        assert tuple(A)==calc[0] and tuple(F)==calc[1]
        d.update(geom_at_reference=[[float(x/f)for x in geom[0]]]+[float(x*f)for x in geom[1:]],
           powers=[float(x/f)for x in F],rear_heights=[float(x)for x in A],
           u_reference=float(u),f=float(f),width_U=1.e-15)
        doc[k]=d
        print(k,d['counts'])
        print([x['range_U']for x in d['segments']if x['reason']=='pass'])
    Path('runs/r3response.json').write_text(json.dumps(doc,indent=2)+'\n')


if __name__=='__main__':run()
