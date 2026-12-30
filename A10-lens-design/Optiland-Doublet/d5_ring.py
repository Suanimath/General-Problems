"""Both lenses from two optical momenta and four d-line Seidel targets.
The resultant for the interior has degree at most 14 (12 generically
after removal of an extra quadratic). Proposals, not certified coverage.
"""
from d5_rankfit import *
import d5_rankfit as rank
from d5_ringexact import parameters
def rays(x,I):
    X=np.atleast_2d(x);L=G[np.atleast_2d(I)]
    c1,c2,t=lens1(X,L).T
    n=L[:,0,1];a=-(n-1.)*c1;h=1.+a*t
    u=a+(n-1.)*h*c2
    z=spectral_matrices(X,L)[0][:,1]
    return np.column_stack([a,u,1./h,z])
def elements(x,u,eta,n):
    return np.column_stack([-x/(n-1.),(u-x)*eta/(n-1.),(1./eta-1.)/x])
def matrices(x,u,n,m,g):
    # Coefficients in t=1/h, with each entry a polynomial in z.
    s0,s1,r0,r1,p0,p1,d0,d1,d2=parameters(x,u,n,np.broadcast_to(g,(len(x),4)).T)
    i=1./(m*m*(m-1.)**2);o=np.ones(len(x));nil=np.zeros(len(x))
    z=np.column_stack([nil,o]);b=add(m,z);a=add(m*u,-z)
    A=np.column_stack([m*m*u*u,-(m*m+1.)*u,o])*i[:,None]
    B=np.column_stack([m*m,m*m+1.,o])*i[:,None]
    diff=(B-A)[:,:2]
    Ta=np.column_stack([m**3*(1.+u**3),m*(m*m+m+1.)*(1.-u*u),(m*m+m+1.)*(1.+u)])*i[:,None]
    T=add(Ta,r0)
    v=mul(r1,z)
    W=add(mul(m*u,Ta),mul(r0,z))
    J=add(mul(z,T),mul(a,b,B))
    Y=add(mul(z,T),mul(m*(1.+u),b,B))
    h0=s0*p0;h1=s0*p1+s1*p0;h2=s1*p1
    F=[mul(h0,J),add(mul(h1,J),mul(h0,v),-mul(1./m,W,Y)),
         add(mul(h2,J),mul(h1,v),-mul(1./m,v,add(W,Y))),add(mul(h2,v),-mul(1./m,v,v))]
    G0=[mul(d0,J),add(mul(d1,J),mul(d0,v),-mul(m*m,A,T,T)),
       add(mul(d2,J),mul(d1,v),-mul(2*m*m*r1,A,T)),add(mul(d2,v),-mul(m*m*r1*r1,A))]
    z2=mul(z,z)
    R=[add(mul(d0,z2),-mul(m**3*h0,B)),add(mul(d1,z2),-mul(m**3*h1,B),
              mul(m*m,add(mul(Ta,Ta),mul(diff,W)))),add(mul(d2,z2),-mul(m**3*h2,B),mul(m*m,diff,v))]
    Wstar=add(mul(s1,W),-mul(s0,v))
    return F,G0,R,Wstar
def res(F,R,debug=False):
    # Homogeneous resultant of a cubic and a quadratic. The four
    # low-order coefficients are symbolically zero.
    a,b,c,d=F;e,f,g=R
    e2=mul(e,e);f2=mul(f,f);g2=mul(g,g);eg=mul(e,g)
    h=add(f2,-2.*eg)
    rows=[mul(a,a,g2,g),-mul(a,b,f,g2),mul(a,c,g,h),-mul(a,d,f,add(h,-eg)),
         mul(b,b,e,g2),-mul(b,c,eg,f),mul(b,d,e,h),
         mul(c,c,e2,g),-mul(c,d,e2,f),mul(d,d,e2,e)]
    val=add(*rows)
    if val.shape[1]>19:
        # The change t=1-x*sigma preserves the degree in z. All
        # higher powers cancel identically, verify roundoff first.
        size=add(*(abs(q)for q in rows))
        top=abs(val[:,19:])/(size[:,19:]+1.e-60)
        assert np.nanmax(top,initial=0.)<2.e-8, np.nanmax(top)
        val=val[:,:19]
    assert val.shape[1]==19
    if debug:return val,add(*(abs(a)for a in rows))[:,:19]
    return val[:,4:]
def apply(arr,i,z,der=False):
    out=[];deriv=[]
    for q in arr:
        p=q[i];v=p[:,-1]
        g=np.zeros(len(i))
        for j in range(p.shape[1]-2,-1,-1):
            if der:g=z*g+v
            v=v*z+p[:,j]
        out.append(v)
        if der:deriv.append(g)
    if der:return np.array(out).T,np.array(deriv).T
    return np.array(out).T
def quad(H):
    C,B,A=H.T
    v=np.sqrt(np.maximum(B*B-4.*A*C,0.))
    y=-.5*(B+np.copysign(v,B))
    return np.column_stack([y/A,C/y])
def bv(H,u):
    a,b,c,d=H.T
    h=a+u*(b+u*(c+u*d))
    d1=b+u*(2.*c+3.*d*u)
    scale=abs(a)+abs(u)*(abs(b)+abs(u)*(abs(c)+abs(u)*abs(d)))
    return h,d1,scale
def refine(i,z,t,F,G0,steps=3):
    z=z.copy();t=t.copy()
    for j in range(steps):
        P,Pz=apply(F,i,z,True);Q,Qz=apply(G0,i,z,True)
        f,ft,sf=bv(P,t);g,gt,sg=bv(Q,t)
        fz=bv(Pz,t)[0];gz=bv(Qz,t)[0]
        det=ft*gz-fz*gt;dt=(g*fz-f*gz)/det;dz=(f*gt-g*ft)/det
        bad=(abs(dt)>.1*(1.+abs(t)))|(abs(dz)>.1*(1.+abs(z)))|~np.isfinite(dt+dz)
        z+=np.where(bad,0.,dz);t+=np.where(bad,0.,dt)
    h,_,a=bv(apply(F,i,z),t);v,_,b=bv(apply(G0,i,z),t)
    return z,t,np.maximum(abs(h)/(a+1.e-40),abs(v)/(b+1.e-40))
def solve_ring(L,x,u,goal,lo=-12.,hi=12.,steps=3):
    n,m=L[:,:,1].T
    F,G0,R,W=matrices(x,u,n,m,goal)
    p=res(F,R)
    ok=np.flatnonzero(np.isfinite(p).all(1)&(np.max(abs(p),1)>0.)&(abs(x*u)>1.e-12))
    i,j,z=proots(p[ok],lo,hi);i=ok[i]
    with np.errstate(all='ignore'):
        t=quad(apply(R,i,z))
        a=apply(F,i,z);b=apply(G0,i,z)
        def quality(v):
            f,g,s=bv(a,v);h,k,r=bv(b,v)
            return np.nan_to_num(abs(f)/(s+1.e-40)+abs(h)/(r+1.e-40),nan=1.e5,posinf=1.e5)
        t=np.where(quality(t[:,0])<quality(t[:,1]),t[:,0],t[:,1])
        z,t,err=refine(i,z,t,F,G0,steps)
        P=elements(x[i],u[i],t,n[i])
        g=np.broadcast_to(goal,(len(L),4))[i]
        K=state(L[i],P,g)
        Y,sq=evaluate(K,P,z)
    return i,j,Y,t,err
def verify(tag='d5_ring',N='16000'):
    X,I,_,_=pools();q=int(N)
    a,i,ss=load('d5_bestApex')
    sel=np.random.default_rng(338751).choice(len(X),min(q,len(X)),replace=False)
    X=np.vstack([a,X[sel]]);I=np.vstack([i,I[sel]]);L=G[I];f=X[:,8]+100.
    goal=mono(X,I)
    n,m=L[:,:,1].T
    x,u,t,z=rays(X,I).T
    F,G0,R,W=matrices(x,u,n,m,goal)
    p,sc=res(F,R,True)
    rel=np.max(abs(p[:,:4])/(sc[:,:4]+1.e-80),axis=1)
    s,t0=apply(F,np.arange(len(x)),z),apply(G0,np.arange(len(x)),z)
    ar=[bv(v,t)for v in (s,t0)]
    error=np.column_stack([abs(q[0])/(1.+q[2]) for q in ar])
    print('coeff',np.quantile(rel,[.5,.99,1.]),error.max(0),'anchor',x[0],u[0],t[0],z[0],flush=True)
    assert np.max(error)<1.e-6 and np.quantile(rel,.99)<1.e-6
    cfg=dict(trials=len(x),seed=338751,defect=[float(np.quantile(rel,v))for v in [.5,.99,1.]],
      eq=error.max(0).tolist(),shape=[float(y[0])for y in [x,u,t,z]],trials_data=[])
    for steps in [0,3,7]:
        i,j,Y,te,e=solve_ring(L,x,u,goal,steps=steps)
        rec=recover(Y,I[i],f[i])
        err=np.nan_to_num(np.max(abs(rec[:,:6]-X[i,:6])/(1.+abs(X[i,:6])),axis=1),nan=1.e50,posinf=1.e50)
        best=np.full(len(x),1.e50);np.minimum.at(best,i,err)
        k=viable(Y,I[i],f[i])
        pr=np.quantile(best,[.5,.9,.95,.99,.999,1.])
        print(steps,len(i),sum(k),sum(best<1.e-7),pr,best[0],flush=True)
        idx=np.flatnonzero(i==0)
        print('ref',Y[idx,3],te[idx],e[idx],k[idx],flush=True)
        cfg['trials_data'].append(dict(steps=steps,quantiles=pr.tolist(),rows=len(i),kept=int(sum(k)),
                 success=int(sum(best<1.e-7)),reference=float(best[0]),roots=Y[idx,3].tolist(),height_inverse=te[idx].tolist(),
                 quality=e[idx].tolist(),usable=k[idx].tolist()))
    assert best[0]<1.e-7 and pr[1]<1.e-5
    Path('runs/'+tag+'.json').write_text(json.dumps(cfg,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
