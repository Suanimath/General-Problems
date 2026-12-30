"""Exact polynomial coefficients, real roots isolated by FLINT, and a
second recovery formula without division by the small momentum in air.
The archive is used only for generating inputs and testing the result.
"""
from flint import fmpq as Q, fmpq_poly as Poly,ctx,arb
import numpy as np
from pathlib import Path
import sys,json,hashlib,time
from d5_sigma import G,mono,recover
def frac(v):
    x,y=float(v).as_integer_ratio()
    return Q(x,y)
def scalar(p,x):
    c=arb(0)
    for j in reversed(list(p)):c=c*x+arb(j)
    return c
def parameters_q(x,u,n,g):
    S,C,E,P=g
    c=-x/(n-1);w=-x/(n*n)
    s=S-w*c*c;q=C-w*c;e=E-w
    a=(n*u-x)/(n-1);l=n*(u-x)/(n-1);b=x/n**2-u
    U0=s-b*a*a;U1=-x*s
    r0=u*q-s+b*a*(u-x)/(n-1);r1=-(u-x)*s
    p0=P+u/n;p1=-x*(u-x)/n
    delta=s*e-q*q
    d0=delta-b*(a*a*e-2*a*q+s)
    d1=-x*delta+2*b*l*(a*q-s)
    d2=-b*l*l*s
    return (U0,U1,r0,r1,p0,p1,d0,d1,d2),(q-b*a,-s)
def build_exact(x,u,n,m,target):
    values,chi=parameters_q(x,u,n,target)
    U0,U1,r0,r1,p0,p1,d0,d1,d2=values
    z=Poly([0,1]);b=m+z;a=m*u-z
    i=1/(m*m*(m-1)**2)
    A=i*(m*m*u-z)*(u-z);B=i*(m*m+z)*(1+z)
    Ta=a*A+b*B;T=Ta+r0
    v=r1*z;W=m*u*Ta+z*r0;J=z*T+a*b*B;Y=J+b*b*B
    h0=U0*p0;h1=U0*p1+U1*p0;h2=U1*p1
    w0=W*Y/m;w1=v*(W+Y)/m;w2=v*v/m
    F=[J*h0-w0,J*h1+v*h0-w1+x*w0,J*h2+v*h1-w2+x*w1,v*h2+x*w2]
    t0=m*m*(Ta*Ta+(B-A)*W);t1=m*m*(B-A)*v
    R=[z*z*d0-m**3*h0*B+t0,z*z*d1-m**3*h1*B+t1-x*t0,z*z*d2-m**3*h2*B-x*t1]
    a,b,c,d=F;e,f,g=R;h=f*f-2*e*g
    poly=(a*a*g**3-a*b*f*g*g+a*c*g*h-a*d*f*(h-e*g)
          +b*b*e*g*g-b*c*e*g*f+b*d*e*h+c*c*e*e*g-c*d*e*e*f+d*d*e**3)
    Wstar=U1*W-U0*v
    numer=a*g*g-c*e*g+d*e*f
    denom=b*g*g-c*f*g+d*(f*f-e*g)
    assert poly.degree()<=18 and not any(poly[j]for j in range(4))
    full,rem=divmod(poly,z**4)
    assert not rem
    if Wstar:
        final,rem=divmod(full,Wstar)
        assert not rem and final.degree()<=12
    else:final=full
    return final,(-numer,denom),values,chi,Ta,T,W,v
def solve_q(x,u,n,m,target,prec=256):
    ctx.prec=prec
    p,nd,q,cc,Ta,T,W,v=build_exact(x,u,n,m,target)
    if p.degree()<=0:return [],dict(degree=p.degree(),total=0,complex=0,failed=1)
    roots=p.complex_roots()
    assert sum(k for a,k in roots)==p.degree()
    x,u,n,m=map(arb,(x,u,n,m))
    U0,U1,r0,r1,p0,p1,d0,d1,d2=map(arb,q)
    _q0,_q1=map(arb,cc)
    rows=[];terms=0;lost=0
    for a,k in roots:
        if not a.imag.is_zero():
            assert not a.imag.contains(0)
            terms+=k;continue
        z=a.real
        de=scalar(nd[1],z)
        if de.contains(0):lost+=k;continue
        w=scalar(nd[0],z)/de
        U=U0+U1*w;eta=1-x*w;r=r0+r1*w
        T0=scalar(Ta,z);Wv=z*r+m*u*T0
        chi=_q0+_q1*w;b=m+z;H=(m*m+z)/(m*m*(m-1)**2)
        if any(q.contains(0)for q in [U,eta,Wv,b,H]):lost+=k;continue
        h=w/eta
        c1=-x/(n-1);c2=(u-x)*eta/(n-1)
        c3=eta*Wv/(U*(m-1))
        gap=(U-m*T0-z*chi)/(eta*Wv)
        t2=U*(T0+r+(m-1)*(1+u)*H*b)/(eta*Wv*H*b*b)
        B=1/eta+gap*u
        rear=B+t2*z
        if rear.contains(0):lost+=k;continue
        coeff=[h,gap,t2,z,rear,c1,c2,c3,-(1+z)/(rear*(m-1)),B]
        o=[float(v)for v in coeff]
        # The forward d-ray must return z within arithmetic enclosure.
        assert (u-B*c3*(m-1)-z).contains(0)
        rows.append((o,int(k),int(z.rel_accuracy_bits()),int(gap.rel_accuracy_bits())))
    assert terms+lost+sum(r[1]for r in rows)==p.degree()
    return rows,dict(degree=int(p.degree()),total=len(rows),complex=int(terms),failed=int(lost))
def direct(X,L):
    # Rational input from geometry, independent of the archive's rounded
    # optical moments. No inverse variables supplied to solve_q().
    f=frac(X[8])+100;n,m=[frac(v)for v in L[:,1]]
    c1,c2,c3=[frac(v)*f/100 for v in X[:3]]
    h=frac(X[3])*10/(n*f);g=frac(X[4])*10/f;k=frac(X[5])*10/(m*f)
    a,b,u,v=map(Q,[1,0,0,1])
    S=C=E=P=Q(0)
    for j,(ni,no,t) in enumerate([(1,n,h),(n,1,g),(1,m,k),(m,1,0)]):
        c=[c1,c2,c3,0][j]
        if j==3:c=-(1+u)/((m-1)*a)
        ik=u+ni*c*a;il=v+ni*c*b
        x=u-(no-ni)*c*a;y=v-(no-ni)*c*b
        w=a*(u/(ni*ni)-x/(no*no))
        S+=w*ik**2;C+=w*ik*il;E+=w*il**2;P+=(no-ni)*c/(ni*no)
        a+=t*x;b+=t*y;u=x;v=y
        if j==0:first=x
        if j==1:gap=x
    return first,gap,n,m,(S,C,E,P)
def run(tag='d5_preciseRing',src='d5_sigma',prec='256',extra='12'):
    prec=int(prec);tic=time.monotonic()
    d=json.loads(Path('runs/'+src+'.json').read_text())
    p=Path('runs/'+src+'.npz')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==d['hash']
    a=np.load(p);X=a['truth'];I=a['I'];L=G[I];truth=a['rays']
    mask=np.minimum.reduce([a[k]for k in ('sigma','sigma_all','t')])>=1.e-7
    idx=np.r_[np.where(mask)[0],np.where(~mask)[0][:int(extra)]]
    assert mask.sum()==d['lost']
    goal=mono(X[idx],I[idx])
    out=dict(input=src,precision=prec,missed=int(mask.sum()),extra=int(extra),tests=[])
    archive=[]
    for j,i in enumerate(idx):
        row=dict(index=int(i),difficult=bool(mask[i]),z=float(truth[i,3]),x=float(truth[i,0]),u=float(truth[i,1]))
        for method in ['rounded','exact']:
            if method=='rounded':args=(*map(frac,(*truth[i,:2],*L[i,:,1])),tuple(map(frac,goal[j])))
            else:args=direct(X[i],L[i])
            rows,s=solve_q(*args,prec=prec)
            s.update(error=None,idx=None)
            if rows:
                vals=np.array([r[0]for r in rows])
                y=recover(vals,np.tile(I[i],(len(vals),1)),X[i,8]+100.)
                error=np.max(abs(y[:,:6]-X[i,:6])/(1.+abs(X[i,:6])),axis=1)
                sel=int(np.argmin(error))
                s.update(error=float(error[sel]),idx=sel,recovered_z=float(vals[sel,3]),
                     gap_bits=rows[sel][3],z_bits=rows[sel][2])
                for r in rows:archive.append([int(i),int(method=='exact'),*r[0]])
            row[method]=s
        out['tests'].append(row)
        if j%10==0:print(j,i,row['rounded']['error'],row['exact']['error'],flush=True)
    for method in ('rounded','exact'):
        vals=[r[method]['error']for r in out['tests']if r['difficult']]
        out[method+'_summary']=dict(solved=sum(y is not None and y<1.e-7 for y in vals),
          missing=sum(y is None for y in vals),worst=max((v for v in vals if v is not None),default=None))
        print(method,out[method+'_summary'],flush=True)
    target=Path('runs/'+tag+'.npz');np.savez_compressed(target,rows=np.asarray(archive))
    out.update(archive=hashlib.sha256(target.read_bytes()).hexdigest(),elapsed=time.monotonic()-tic)
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
