"""Inverse construction in the air gap. Rational tests and a floating solver.
Lengths use the C-line EFL as unit, except in explicit conversions.
"""
from pathlib import Path
from fractions import Fraction as Q
from math import sqrt,copysign
import json


def polynomial(n,N,m,M,a,t,p,g,k,h):
    # n,m are C-line indices. N,M are F-line indices.
    c0=(1-a)*n/(t*(n-1))
    c1=(c0-p/(n-1))/a
    aF=1-t*c0*(N-1)/N
    pF=(N-1)*(c0-aF*c1)
    b=a-g*p
    B=aF-g*pF
    r=(M-1)/(m-1)
    mu=m/M
    alpha=r*B/b
    beta=alpha*p-pF
    # At C, v is the reduced slope within the back glass.
    # At F, it is V=alpha*v+beta. The back height A is e(v)/d(v).
    d1=mu*alpha-k
    d0=mu*beta
    e1=b*d1+k*(b+h)-B
    e0=b*d0
    j1=e1+h*d1
    j0=e0+h*d0
    c2=alpha*e1-r*k*j1
    c1q=(beta+k)*e1+alpha*e0-r*k*(j0+j1)
    c0q=(beta+k)*e0-r*k*j0
    return (c2,c1q,c0q),(d1,d0,e1,e0,b,B,alpha,beta,c0,c1)


def reconstruct(data,params,v):
    n,N,m,M,a,t,p,g,k,h=params
    d1,d0,e1,e0,b,B,alpha,beta,c0,c1=data
    u=m*(k*(b+h)-B)/(d1*v+d0)
    A=(e1*v+e0)/(d1*v+d0)
    c2=-(v+p)/((m-1)*b)
    c3=-(v+1)/((m-1)*A)
    return u,A,c0,c1,c2,c3


def roots(poly):
    a,b,c=map(float,poly)
    if not a:return [-c/b]
    z=b*b-4*a*c
    if z<0:return []
    u=-.5*(b+copysign(sqrt(z),b))
    if u==0:return [0.]
    return [u/a,c/u]


def case(path):
    rec=json.loads(Path(path).read_text())
    if not rec.get('eligible') or not rec.get('official'):return None
    rows=rec['prescription']['surfaces']
    elem=rec['geometry']['elements']
    def cur(j):
        radius=rows[j]['radius_mm']
        return 1/Q(radius) if radius else Q(0)
    c0,c1,c2,c3=(cur(e[key])for e in elem for key in ('front_surface','back_surface'))
    t,u=[Q(e['center_thickness_mm']) for e in elem]
    g=sum(Q(rows[k]['thickness_after_mm']) for k in range(elem[0]['back_surface'],elem[1]['front_surface']))
    (N,nd,n),(M,md,m)=([Q(v) for v in r['refractive_indices_FdC']] for r in elem)
    def para(L,R):
        a=1-(L-1)*c0*t/L
        p=(L-1)*(c0-a*c1)
        b=a-g*p
        v=-p-(R-1)*b*c2
        A=b+u*v/R
        F=-v-(R-1)*c3*A
        return a,p,b,v,A,F
    a,p,b,v,A,F=para(n,m)
    aF,pF,B,V,AF,FF=para(N,M)
    k=FF/F
    h=AF/k-A
    args=n,N,m,M,a,t*F,p/F,g*F,k,h
    poly,data=polynomial(*args)
    assert data[-2:]==(c0/F,c1/F)
    assert data[4:6]==(b,B)
    assert data[6]*v/F+data[7]==V/F
    aa,bb,cc=poly
    assert (aa*v/F+bb)*v/F+cc==0
    ideal=(u*F,A,c0/F,c1/F,c2/F,c3/F)
    assert reconstruct(data,args,v/F)==ideal
    fl=tuple(map(float,args))
    pol,dat=polynomial(*fl)
    cand=[]
    for root in roots(pol):
        try:
            got=reconstruct(dat,fl,root)
            err=max(abs(x-float(y))for x,y in zip(got,ideal))
            good=got[0]>0 and got[1]>.5
            cand.append((err,root,good))
        except ZeroDivisionError:pass
    assert cand and min(cand)[0]<1.e-7
    return dict(key=Path(path).name.split('.')[0],exact_polynomial_residual=0,
                exact_recovered=True,parameters=fl[4:],absolute_float_error=min(cand)[0],
                n_real=len(cand),n_positive=sum(v[2]for v in cand),C_focal_mm=float(1/F))


def check():
    # A fixed check set keeps the study independent of concurrently found designs.
    keys='r3focus r2edge r2flint00 r2pair01 r2reverse r2quartz r2silica track150 alt11 alt15 alt16 alt6 firstref_0 r2exit r2finite r2back r2air1 r2air2 r2air4 r2bond15 r2bond16 r2bond6 r2bond8 r2fit180 r2fit200 r2half120 plane margin nominal'.split()
    cases=[case('models/'+key+'.report.json') for key in keys]
    assert all(cases)
    e=max(d['absolute_float_error'] for d in cases)
    print('rational',len(keys),'max error',e,'both positive',sum(d['n_positive']==2 for d in cases))
    print(cases[0])
    Path('runs/r3split_check.json').write_text(json.dumps(dict(n=len(cases),maximum_recovery_error=e,
                                                            cases=cases),indent=2)+'\n')


if __name__=='__main__':check()

