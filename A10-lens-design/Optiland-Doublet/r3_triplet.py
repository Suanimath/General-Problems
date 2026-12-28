"""Exact six-response inverse for two centered thick lenses in air.

Unit positive incident ray. A is height at the rear surface, F minus the
exit momentum. All lengths can be in mm or scaled to f=1. Each column of
the two 3x3 systems is a wavelength triple. Fraction arithmetic for proof.
"""
from r3_dispersion import Q,chart,spectrum,readopt,Path,json,names,G
from math import prod
from operator import sub


def det(a,b,c):
    return a[0]*(b[1]*c[2]-b[2]*c[1])+a[1]*(b[2]*c[0]-b[0]*c[2])+a[2]*(b[0]*c[1]-b[1]*c[0])


def lin(a,b,c,r):
    D=det(a,b,c)
    return det(r,b,c)/D,det(a,r,c)/D,det(a,b,r)/D


def response(c,t,g,u,n,m):
    c0,c1,c2,c3=c
    def one(n,m):
        a=1-t*c0*(n-1)/n
        p=(n-1)*(c0-c1*a)
        b=a-g*p
        v=-p-c2*(m-1)*b
        A=b+u*v/m
        F=-v-c3*(m-1)*A
        return A,F
    return list(zip(*(one(p,q) for p,q in zip(n,m))))


def solve(n,m,A,F,u):
    N=[x-1 for x in n]
    D=[(x-1)/x for x in n]
    B=[a*(x-1)/x for a,x in zip(A,m)]
    rhs=[1-a-u*f/x for a,f,x in zip(A,F,m)]
    ga,hy,uc3=lin(N,D,B,rhs)
    c3=uc3/u
    V=[f+c3*(x-1)*a for f,x,a in zip(F,m,A)]
    b=[a+u*v/x for a,v,x in zip(A,V,m)]
    y,g,gc2=lin(D,V,[-(x-1)*a for x,a in zip(m,b)],[1-a for a in b])
    gc1=1-hy/y
    gc0=ga+gc1*(1-y)
    return [gc0/g,gc1/g,gc2/g,c3],y*g/gc0,g,u


def coefficients(n,m):
    s,S=spectrum(n);z,Z=spectrum(m)
    P=chart(n,m)
    R=(S-Z)/(n[0]*n[2]*(s-Z))
    d=[(x-1)*(1/x-R) for x in n]
    H=[(x-1)/x-P*i for x,i in zip(n,d)]
    d1=(d[0]-d[2])/(1/m[0]-1/m[2]);d0=d[0]-d1/m[0]
    H1=(H[0]-H[2])/(m[0]-m[2]);H0=H[0]-H1*m[0]
    assert H[1]==H0+m[1]*H1 and d[1]==d0+d1/m[1]
    dstar=d0+d1
    L=H0+H1+P*dstar
    E=H0+P*d1
    return P,R,d1,dstar,L,E


def inverse(n,m,A,U):
    P,R,d1,d,L,E=coefficients(n,m)
    w=(1-A-U)/d
    y=(U+(1-A)*w*d1)/(U*(P/w+E)+L*w*d1)
    h=w/y
    g=1-A-U-y*L
    c1=(1-h)/g
    c2=(P/h-1)/g
    c0=c1*(1-y)-w*R/g
    c3=(1+w*d1/U)/A
    return [c0,c1,c2,c3],y/c0,g,U


def prove(n,m):
    P,R,d1,d,L,E=coefficients(n,m)
    h0=L/d
    tests={'0<R<1':0<R<1,'dstar<0':d<0,'L>0':L>0,'d1<0':d1<0,
           'h0<=Pi<=1':h0<=P<=1,'d1<=E<=h0*d1':d1<=E<=h0*d1}
    return dict(sufficient=all(tests.values()),tests=tests,constants=dict(zip(
        ('Pi','R','d1','dstar','L','E','h0','h0*d1'),map(float,(P,R,d1,d,L,E,h0,h0*d1)))))


def check(layout,n,m):
    c,t,g,u=layout
    A,F=response(*layout,n,m)
    recovered=solve(n,m,A,F,u)
    assert layout==recovered
    assert all(isinstance(x,Q)for x in (*c,t,g,u,*A,*F))
    return A,F


def run():
    refs=json.loads(Path('runs/r3dispersion.json').read_text())['designs']
    lines=[]
    for ref in refs:
        key=ref['key']
        d,c,t,g,u,n,m=readopt(Path('models/'+key+'.report.json'))
        reg=g!=0 and c[0]!=0
        if reg:
            A,F=check((c,t,g,u),n,m)
        else:A,F=response(c,t,g,u,n,m)
        # Keep the original d-line Gaussian back distance and rear thickness in
        # units of its original focal length. Demand equal A,F in all colours.
        force=inverse(n,m,A[1],u*F[1])
        AA,FF=check(force,n,m)
        assert len(set(AA))==len(set(FF))==1 and AA[0]==A[1] and FF[0]==1
        cc,tt,gg,uu=force
        h=1-gg*cc[1]
        assert h*(1+gg*cc[2])==chart(n,m)
        assert AA[0]+gg+uu==1-tt*cc[0]*coefficients(n,m)[4]
        proof=prove(n,m)
        if proof['sufficient']:assert min(tt,gg,uu)<=0
        lines.append(dict(key=key,exact_six_inverse_checked=reg,ideal=proof,
            ideal_back_preserved_mm=float(A[1]/F[1]),forced_gap_mm=float(gg/F[1]),
            forced_t_mm=float(tt/F[1]),forced_u_mm=float(uu/F[1]),
            forced_curvature_inv_mm=[float(x*F[1]) for x in cc]))
    assert lines[0]['ideal']['sufficient']
    doc=dict(rows=lines,six_checked=sum(r['exact_six_inverse_checked'] for r in lines),
             twin_charts_checked=len(lines),exact_mismatches=0)
    Path('runs/r3triplet.json').write_text(json.dumps(doc,indent=2)+'\n')
    print(doc['six_checked'],'nondegenerate finite colour response inverses,',len(lines),'two-solve ideal checks')
    print(lines[0])


if __name__=='__main__':run()
