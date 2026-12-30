"""Front reduced thickness divided by axial height, valid also at a
plane first surface. Keep the polynomial residual minimum per branch.
"""
from d5_ring import *
def sigma_front(x,u,w,n):
    y=1.-x*w
    return np.column_stack([-x/(n-1.),(u-x)*y/(n-1.),w/y])
def param(x,u,n,goals):
    S,Q,E,P=np.broadcast_to(goals,(len(x),4)).T
    c=-x/(n-1.);w=-x/(n*n)
    s=S-w*c*c;q=Q-w*c;e=E-w
    a=(n*u-x)/(n-1.);l=n*(u-x)/(n-1.);b=x/n**2-u
    U0=s-b*a*a;U1=-x*s
    r0=u*q-s+b*a*(u-x)/(n-1.);r1=-(u-x)*s
    p0=P+u/n;p1=-x*(u-x)/n
    delta=s*e-q*q
    d0=delta-b*(a*a*e-2*a*q+s)
    d1=-x*delta+2*b*l*(a*q-s)
    d2=-b*l*l*s
    return U0,U1,r0,r1,p0,p1,d0,d1,d2
def polyfr(x,u,n,m,g):
    U0,U1,r0,r1,p0,p1,d0,d1,d2=param(x,u,n,g)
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
    return (A,B,diff,Ta,T,v,W,J,Y),(U0,U1,r0,r1,p0,p1,d0,d1,d2)
def sigma_matrices(x,u,n,m,g):
    parts,p=polyfr(x,u,n,m,g)
    A,B,diff,Ta,T,v,W,J,Y=parts
    U0,U1,r0,r1,p0,p1,d0,d1,d2=p
    h0=U0*p0;h1=U0*p1+U1*p0;h2=U1*p1
    wy=[mul(1./m,W,Y),mul(1./m,v,add(W,Y)),mul(1./m,v,v)]
    F=[add(mul(J,h0),-wy[0]),add(mul(J,h1),mul(v,h0),-wy[1],mul(x,wy[0])),
       add(mul(J,h2),mul(v,h1),-wy[2],mul(x,wy[1])),add(mul(v,h2),mul(x,wy[2]))]
    Gx=[mul(m*m,A,T,T),mul(2.*m*m*r1,A,T),mul(m*m*r1*r1,A)]
    G0=[add(mul(J,d0),-Gx[0]),add(mul(J,d1),mul(v,d0),-Gx[1],mul(x,Gx[0])),
       add(mul(J,d2),mul(v,d1),-Gx[2],mul(x,Gx[1])),add(mul(v,d2),mul(x,Gx[2]))]
    z2=np.column_stack([np.zeros((len(x),2)),np.ones(len(x))])
    rt0=mul(m*m,add(mul(Ta,Ta),mul(diff,W)))
    rt1=mul(m*m,diff,v)
    R=[add(mul(d0,z2),-mul(m**3*h0,B),rt0),add(mul(d1,z2),-mul(m**3*h1,B),rt1,-mul(x,rt0)),
       add(mul(d2,z2),-mul(m**3*h2,B),-mul(x,rt1))]
    Wstar=add(mul(U1,W),-mul(U0,v))
    return F,G0,R,Wstar
def scored(P,Q,t):
    a=bv(P,t);b=bv(Q,t)
    return np.nan_to_num(abs(a[0])/(a[2]+1.e-60)+abs(b[0])/(b[2]+1.e-60),nan=1.e10,posinf=1.e10)
def correct(i,z,t,F,G0,steps=4):
    # The best normalized residual is preserved. Keep a slightly larger
    # trust region for a nearly double root in t, near the z-axis.
    z=z.copy();t=t.copy()
    best=np.full(len(z),np.inf);zs=z.copy();ts=t.copy()
    for k in range(steps+1):
        P,Pz=apply(F,i,z,True);Q,Qz=apply(G0,i,z,True)
        f,ft,sf=bv(P,t);g,gt,sg=bv(Q,t)
        err=abs(f)/(sf+1.e-60)+abs(g)/(sg+1.e-60)
        ok=err<best
        best[ok]=err[ok];zs[ok]=z[ok];ts[ok]=t[ok]
        if k==steps:break
        fz=bv(Pz,t)[0];gz=bv(Qz,t)[0]
        det=ft*gz-fz*gt;dt=(g*fz-f*gz)/det;dz=(f*gt-g*ft)/det
        bad=(abs(dt)>.22*(1.+abs(t)))|(abs(dz)>.12*(1.+abs(z)))|~np.isfinite(dt+dz)
        z+=np.where(bad,0.,dz);t+=np.where(bad,0.,dt)
    return zs,ts,best
def nearest(H):
    # Extract [1,t,t^2] from the largest cross product of two
    # Bezoutian rows. At a common root the Bezoutian kernel is nonzero.
    F,G=H
    s=lambda j,k: F[:,j]*G[:,k]-F[:,k]*G[:,j]
    a,b,c,d,e,h=s(1,0),s(2,0),s(3,0),s(3,0)+s(2,1),s(3,1),s(3,2)
    v=np.empty((len(F),3,3))
    v[:,0]=np.column_stack([a,b,c]);v[:,1]=np.column_stack([b,d,e]);v[:,2]=np.column_stack([c,e,h])
    sub=np.cross(v,np.roll(v,-1,axis=1))
    j=np.argmax(np.max(abs(sub),axis=2),axis=1)
    u,w,y=sub[np.arange(len(j)),j].T
    return np.where(abs(u)>abs(w),w/u,y/w)
def solve_sigma(L,x,u,goal,lo=-12.,hi=12.,steps=4,method='sigma',expand=False):
    n,m=L[:,:,1].T
    F,G0,R,W=(matrices if method=='t'else sigma_matrices)(x,u,n,m,goal)
    p=res(F,R)
    ok=np.flatnonzero(np.isfinite(p).all(1)&(np.max(abs(p),1)>0.)&(abs(u)>1.e-14))
    i,j,z=proots(p[ok],lo,hi);i=ok[i]
    with np.errstate(all='ignore'):
        H=apply(R,i,z)
        a=apply(F,i,z);b=apply(G0,i,z)
        t=np.column_stack([quad(H),nearest((a,b))])
        if expand:
            i=np.repeat(i,3);j=np.repeat(j,3);z=np.repeat(z,3);t=t.ravel()
        else:
            errs=np.column_stack([scored(a,b,q)for q in t.T])
            t=t[np.arange(len(t)),np.argmin(errs,axis=1)]
        z,t,err=correct(i,z,t,F,G0,steps)
        P=(elements if method=='t'else sigma_front)(x[i],u[i],t,n[i])
        g=np.broadcast_to(goal,(len(L),4))[i]
        Y,dev=evaluate(state(L[i],P,g),P,z)
    return i,j,Y,t,err
def archived(q=16000):
    X,I,_,_=pools();a,i,ss=load('d5_bestApex')
    sel=np.random.default_rng(338751).choice(len(X),min(q,len(X)),replace=False)
    X=np.vstack([a,X[sel]]);I=np.vstack([i,I[sel]])
    return X,I
def verify(tag='d5_sigma',N='16000'):
    X,I=archived(int(N));L=G[I];f=X[:,8]+100.
    target=mono(X,I)
    n,m=L[:,:,1].T
    x,u,e,z=rays(X,I).T
    T=lens1(X,L)[:,2]*e
    F,G0,R,W=sigma_matrices(x,u,n,m,target)
    p,sc=res(F,R,True)
    rel=np.max(abs(p[:,:4])/(sc[:,:4]+1.e-80),axis=1)
    row=np.arange(len(I))
    P,Pz=apply(F,row,z,True);Q,Qz=apply(G0,row,z,True)
    ft=bv(P,T)[1];gz=bv(Qz,T)[0];fz=bv(Pz,T)[0];gt=bv(Q,T)[1]
    norm=np.maximum(np.hypot(ft,fz)*np.hypot(gt,gz),1.e-60)
    jac=abs(ft*gz-gt*fz)/norm
    error=scored(P,Q,T)
    print('precision',np.quantile(rel,[.5,.99,1]),np.quantile(error,[.5,.99,1]),flush=True)
    assert np.quantile(error,.99)<1.e-7 and np.quantile(rel,.99)<1.e-6
    cfg=dict(trials=len(x),seed=338751,variants=[])
    store=dict(rays=np.c_[x,u,e,z],I=I,truth=X,mat_defect=error,jac=jac)
    bestall=np.full(len(X),1.e50)
    for method,ex in [('t',False),('sigma',False),('sigma',True)]:
        ii=np.arange(len(X)) if not ex else np.flatnonzero(bestall>1.e-7)
        i,j,Y,te,eh=solve_sigma(L[ii],x[ii],u[ii],target[ii],method=method,expand=ex)
        i=ii[i]
        rec=recover(Y,I[i],f[i])
        err=np.nan_to_num(np.max(abs(rec[:,:6]-X[i,:6])/(1.+abs(X[i,:6])),axis=1),nan=1.e50,posinf=1.e50)
        best=np.full(len(x),1.e50);np.minimum.at(best,i,err)
        bestall=np.minimum(bestall,best)
        q=np.quantile(best[ii],[.5,.9,.95,.99,.999,1.])
        count=int(sum(best<1.e-7))
        label=method+('_all'if ex else '')
        print(label,len(ii),len(i),count,sum(bestall<1.e-7),q,best[0],flush=True)
        store[label]=best
        cfg['variants'].append(dict(method=label,input=len(ii),roots=len(i),individual=count,
           union=int(sum(bestall<1.e-7)),quantiles=q.tolist(),reference=float(best[0]) if not ex else None))
    bad=bestall>1.e-7
    metrics={'out_of_range':abs(z)>=12.,'near_x':abs(x)<1.e-4,'near_u':abs(u)<1.e-4,
       'vsmall1':abs(e)<1.e-4,'small_s':abs((param(x,u,n,target)[0]+T*param(x,u,n,target)[1])/e)<1.e-4,
       'almost_plane2':abs(u-x)<1.e-4,'ill_conditioned':jac<1.e-6,
       'singular_exit':np.minimum(abs(z+m),abs(z+m*m))<1.e-4,'defective':error>1.e-9}
    cfg['classification']={k:[int(sum(a)),int(sum(a&bad))]for k,a in metrics.items()}
    cfg['lost']=int(sum(bad));cfg['unknown']=int(sum(bad&~np.any(np.column_stack(list(metrics.values())),1)))
    print('classification',cfg['lost'],cfg['unknown'],cfg['classification'],flush=True)
    p=Path('runs/'+tag+'.npz')
    np.savez_compressed(p,**store)
    cfg['hash']=hashlib.sha256(p.read_bytes()).hexdigest()
    Path('runs/'+tag+'.json').write_text(json.dumps(cfg,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
