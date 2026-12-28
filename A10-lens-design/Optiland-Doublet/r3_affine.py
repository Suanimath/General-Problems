"""A physical, nonsingular rear map. It includes a flat last face and
gives linear coefficients of actual rear thickness u and actual BFD B.
The coefficients depend on the dimensionless y=-c4 u. No division by c4.
"""
from r3_action import *
from r3_lastangle import before
from r3_skew import step
from fractions import Fraction as Q


def transfer(inc,m,x,y):
    p,A,L=inc
    w=pz(p,m);U=scale(1.-y,p)-scale(x,A)
    H=dot(U,U)+(x*L)**2
    gamma=np.sqrt(m*m-H)
    delta=np.sqrt(1.-H)
    den=m*m-dot(p,U)+w*gamma
    T=p-U
    def project(v):
        hit=scale(1./w,v-scale(dot(T,v)/den,p))
        return v-scale(gamma-delta,hit)
    # x*hit can be evaluated by the very same matrix even for x=0.
    out=project(T)
    P=U+out
    W=w-(gamma-delta)*(1.-dot(T,T)/den)
    return scale(1./W,project(A)),scale(1./W,project(p)),scale(1./W,P),P,W,H


def gauss(c,t,g):
    n,m=g
    a=1-(n-1)*t[0]*c[0]/n
    r=(n-1)*(c[1]*a-c[0])
    b=a+t[1]*r
    R=r/b
    d=(R-(m-1)*c[2])/m
    E=-(m-1)*c[3]*(1+t[2]*d)-m*d
    return b,R,d,E


def verify_fc(c,t,g):
    c,t=[list(map(Q,v))for v in (c,t)]
    T=[list(map(Q,v))for v in g]
    q=[gauss(c,t,(n,m)) for n,m in zip(*T)]
    b,R,d,E=map(list,zip(*q))
    F=b[1]*E[1];x=-c[-1];u=t[2];y=x*u;C=c[2]
    m=T[1];dm=m[0]-m[2]
    A=(R[1]+F/b[1])/(m[1]-1)
    a=A-C
    assert x==a-d[1]*y
    dev=[d0-d[1]for d0 in d]
    for j in range(3):
        assert E[j]==(m[j]-1)*(a+dev[j]*y)-m[j]*d[j]
        assert dev[j]==((R[j]-R[1])-(m[j]-m[1])*(C+d[1]))/m[j]
    slope=(d[0]+d[2]-d[1])*(a-d[1])-dev[0]*dev[2]*(1-y)
    e=(R[0]-R[2])/dm-A
    fc=(1+u*d[0])/E[0]-(1+u*d[2])/E[2]
    assert fc*E[0]*E[2]==dm*(e-u*slope)
    assert e*a-(d[1]*e+slope)*y==x*(e-u*slope)
    assert (C+x-(m[1]-1)*C*y/m[1])==A-R[1]*y/m[1]
    return [float(v)for v in (e,slope,fc,d[1],a)]


def test(key):
    c,t,g=data(key)
    coeff=verify_fc(c,t,g)
    dtype=np.longdouble
    q,p,_=inputs()
    c,t,g,q,p=[k.astype(dtype)for k in (c,t,g,q,p)]
    w=before(c,t,g,q,p)
    inc=w[:3]
    checks=[];m=g[1,None,:,None]
    for j,x in enumerate((-c[-1],0.,dtype('1e-22'),dtype('-1e-22'),dtype('-.001'),dtype('.002'))):
        cc=c.copy();cc[-1]=-x
        tt=t.copy()
        if j:tt[2]=2+dtype(j)/3
        u,B=tt[2],tt[3]
        with np.errstate(invalid='ignore'):
            Z,L,V,P,W,H=transfer(inc,m,x,x*u)
            X0,P0,_,_=action(cc,tt,g,q,p)
        if not np.isfinite(X0).all()and j>0:continue
        assert np.all(W>0.)and np.min(1-H)>0.
        X=Z+u*L+B*V
        ex,ep,ew=[float(np.max(abs(k)))for k in (X-X0,P-P0,W-pz(P0,1.))]
        assert ex<5.e-11 and max(ep,ew)<1.e-12,(key,x,ex,ep,ew)
        checks.append(dict(x=float(x),u=float(u),max_mm=ex,max_p=ep,max_w=ew,rays=int(W.size)))
    return dict(key=key,FC_coefficients=coeff,trials=checks)


def run():
    labels=[obj['key'] for obj in json.loads(Path('runs/r3lastangle.json').read_text())]
    stats=[test(key)for key in labels]
    cases=[t for s in stats for t in s['trials']]
    doc=dict(systems=len(stats),variants=len(cases),planar=sum(t['x']==0. for t in cases),
             rays=sum(t['rays']for t in cases),worst_mm=max(t['max_mm']for t in cases),
             worst_p=max(t['max_p']for t in cases),worst_w=max(t['max_w']for t in cases))
    print(doc);doc['results']=stats
    Path('runs/r3affine.json').write_text(json.dumps(doc,indent=2)+'\n')


if __name__=='__main__':run()

