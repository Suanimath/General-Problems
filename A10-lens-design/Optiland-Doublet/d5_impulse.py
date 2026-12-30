"""Exact real-ray residuals pulled back to the entrance by the inverse
d-line transfer after every refraction. No paraxial substitution for actual
Snell refraction. The leading terms are returned as diagnostics.
"""
from d5_quint import *
def dot(x,y):return np.sum(x*y,-1,keepdims=True)
def norm(q):return dot(q,q)
def slope_jump(x,i):
    c,d,n,L,pre=optical(x,i)
    # Physical millimetres. The linear coordinates at a plane are (L/nd,p),
    # where L=w*Y for longitudinal momentum w and vertex-plane height Y.
    q=pre[:,:,:2];p=pre[:,:,2:]
    h=n[:,:4];k=n[:,1:]
    dP=-(k-h)[:,:,None]*c[:,:,None]*q
    U=(p+dP)/k[:,:,None]-p/h[:,:,None]
    E=-((k-h)/(h*k))[:,:,None]*(p+(c*h)[:,:,None]*q)
    assert np.max(abs(U-E))<1.e-10*max(1.,np.abs(U).max())
    D=(p+dP)[:,-1,1]
    return c,d,n,L,pre,U,D
def impulse(x,i,slot=10,nr=6,mt=10,full=False):
    assert slot in (10,0)
    c,d,n,L,pre,U,D=(q[0] for q in slope_jump(x,i))
    f=100.+x[8]
    Q=nodes(nr,mt,full)
    ang=np.arange(3)*np.pi/120.
    s=np.stack([ang*0.,np.sin(ang)],-1)[:,None,None,:]
    co=np.cos(ang)[:,None,None,None]
    q=6.25*Q[None,None,:,:2]
    X=q*co
    if slot==0:X=X-s*(c[0]*norm(q)/(1.+np.sqrt(1.-c[0]**2*norm(q))))
    angular=q[:,:,:,0:1]*s[...,1:2]
    Y=s;ds=np.zeros((3,3,len(Q),2))
    raw=[];cubic=[];color=[];res=[];errors=[];lines=[]
    for j in range(4):
        nd,md=n[j:j+2]
        N=L[j//2][None,:,None,None]
        nb,mb=(np.ones_like(N),N)if j%2==0 else (N,np.ones_like(N))
        nd0=nd if j%2 else md
        chi=(N-nd0)/(nd0-1.)
        ci=c[j]
        a,b,u,v=pre[j];om,eta=U[j]
        # Forward physical state before refraction and angular invariant.
        y0=a*q+b*s
        p0=u*q+v*s
        w0=p0+ci*nd*y0
        H=nd*(a*X+b*Y)
        p=u*X+v*Y
        r=p+ci*H
        pin=norm(p);J=norm(r)+ci*ci*angular**2
        with np.errstate(invalid='raise',divide='raise'):
            try:w=np.sqrt(nb*nb-pin);ga=np.sqrt(nb*nb-J);gb=np.sqrt(mb*mb-J)
            except FloatingPointError:raise ArithmeticError('Snell')
        sag=ci*norm(H)/(nb*nb-dot(r,p)+w*ga)
        if np.min(1.-ci*sag)<=0.:raise ArithmeticError('cap')
        hit=(H+p*sag)/w
        Qj=(md-nd)/nd
        C=nd*(1.+chi)*(1.+(N+1.)/(ga+gb))/((nb+ga)*(mb+gb))
        kick=(chi+pin/(nb+w)+C*J)*hit+sag*p
        reference=((gb-ga)/Qj)*hit-H
        errors.append([float(np.max(abs(kick-reference))),float(np.max(abs(chi))),float(np.max(abs(kick)))])
        lead=chi*y0
        mono=(norm(p0)/(2*nd)+norm(w0)/(2*md))*y0+.5*ci*norm(y0)*p0
        raw.append(om*kick);color.append(om*lead);cubic.append(om*mono);res.append(om*(kick-lead-mono))
        lines.append([om*a,om*b])
        X=X-eta*kick;ds=ds+om*kick;Y=s+ds
    p=-X/f+D*Y
    w=np.sqrt(1.-norm(p))
    Yp=(ds+s*norm(p)/(1.+w))*f/w
    slope=p/w
    def center(A):
        t=A.copy()
        t[...,1]-=(np.einsum('fcr,r->f',A[...,1],Q[:,2])/3.)[:,None,None]
        return (t*(np.sqrt(Q[:,2])/.060)[None,None,:,None]).ravel()
    R=center(Yp);J=center(slope)
    df=-(R@J)/(J@J)
    r=R+df*J
    P=(L[:,1]-L[:,2])/(L[:,0]-L[:,2])
    T=target(x,np.asarray(i))[0]
    A,B=np.reshape(lines,(2,2,2)).sum(axis=1)[0]
    V1=(L[0,1]-1.)/(L[0,0]-L[0,2])
    E=(np.array([1.,0.,0.])-P[1]*np.array([1.,0.,1.]))[None,:,None,None]
    pred=E*(T[4]*q/f+T[5]*s)+np.array([1.,0.,1.])[None,:,None,None]*(P[1]-P[0])/V1*(A*q+B*s)
    err=float(np.max(np.abs(pred-sum(color))))
    assert err<1.e-9
    p0=-q/f+D*s
    sph=sum(cubic)+s*norm(p0)*.5
    geom=f*np.broadcast_to(sph,ds.shape)
    chrom=f*pred
    extra=Yp-geom-chrom
    parts=np.stack([center(j) for j in [geom,chrom,extra,df*slope]])
    assert np.max(abs(parts.sum(axis=0)-r))<1.e-10
    p_err=np.max(np.abs((sum(raw)-sum(res)-sum(color))-sum(cubic)))
    return r,df,dict(slope_jumps=U.tolist(),local_residual=np.array(errors).tolist(),sensor_factors=[D,A,B],
        check=float(p_err),FC_error=err,gram=(parts@parts.T).tolist(),score=r@r,
        contribution=[np.linalg.norm(center(k*f)) for k in raw],
        higher=[np.linalg.norm(center(k*f))for k in res])
def trial(tag='d5_impulse',count='102'):
    rng=np.random.default_rng(5489);tic=time.monotonic()
    refx,mi,s=load('d5_bestApex')
    x,i,_,_=pools()
    ix=np.sort(rng.choice(len(x),int(count),replace=False))
    rows=[];comp=[];invalid=0
    for j in [-1,*ix]:
        v,b=(refx,mi) if j<0 else (x[j],i[j])
        for slot in [0,10]:
            n,m=(16,32)if j<0 else (4,7)
            try:w,g,state=ref.trace(v,b,slot,n,m)
            except ArithmeticError:continue
            try:r,df,y=impulse(v,b,slot,n,m)
            except ArithmeticError:invalid+=1;continue
            check=[float(np.linalg.norm(w-r)/max(.02,np.linalg.norm(w))),abs(float(df-state[21])),
                np.max(np.array(y['local_residual'])[:,0]),y['FC_error'],y['check']]
            rows.append(check)
            if j<0:
                print(slot,'anchor',w@w,r@r,check,flush=True)
                comp.append(dict(slot=slot,score0=float(w@w),score1=float(r@r),Y=y))
    out=dict(count=len(rows),invalid=invalid,anchor=comp,seed=5489,
            maxerr=np.max(np.array(rows),axis=0).tolist(),elapsed=time.monotonic()-tic)
    print(out['count'],out['invalid'],out['maxerr'],flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
    assert invalid==0 and max(out['maxerr'])<1.e-6
if __name__=='__main__':trial(*sys.argv[1:])

