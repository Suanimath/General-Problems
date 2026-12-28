"""Invert the four spherical faces from ONE finite marginal ray.
Fix its three internal transverse momenta and prescribe image error, sine
error, mixed action and axial dispersion derivative. The spacings lie on a
straight line. A cubic in one path-length parameter enforces focal length.
All lengths in mm. No paraxial approximation to the selected ray.
"""
from r3_glass import *
from r3_pencil import data,para
from math import copysign


def media(g):
    n,m=g[:,1]
    return np.array([1.,n,1.,m,1.]),np.array([g[0,0]-g[0,2],0.,g[1,0]-g[1,2],0.])


def trace(c,t,n,rho=6.25,s=0.):
    """Direct Snell trace. S includes the incident plane wave and subtracts
    the on-axis chief optical length at the same material parameter."""
    p=s;w=np.sqrt(1.-p*p);x=rho
    q=0.;height=[];sag=[];mom=[];axial=[];u=[];length=[]
    S=rho*s
    for j in range(4):
        k=c[j];a=n[j];b=n[j+1]
        T=w-k*x*p
        H=np.sqrt(T*T-(k*x*a)**2)
        l=k*x*x/(T+H)
        S+=a*a*l
        if j:length.append(q+l)
        X=x+l*p;z=l*w
        K=(b*b-a*a)/(H+np.sqrt(H*H+b*b-a*a))
        p-=k*K*X;w+=K*(1.-k*z)
        q=(t[j]-z)/w;x=X+p*q
        S+=b*b*q-b*t[j]
        height.append(X);sag.append(z);mom.append(p);axial.append(w);u.append(K)
    length.append(q)
    return (x,p,S,*map(np.asarray,[height,sag,mom,axial,u,length]))


def sphere(n,p):
    w=np.sqrt(n[1:]**2-p**2)
    dp=np.diff(np.r_[0.,p]);dw=np.diff(np.r_[1.,w])
    K=np.sign(np.diff(n))*np.hypot(dp,dw)
    k=-dp/K;z=dw/K
    assert np.all(z>0.) and np.all(z*w-k*p>0.) and np.all(z*np.r_[1.,w[:3]]-k*np.r_[0.,p[:3]]>0.)
    return w,k,k/(1+z)


def direct_f(n,k,Y,t):
    a=1;v=0
    for j in range(4):
        v-=(n[j+1]-n[j])*k[j]*a/Y[j]
        if j<3:a+=v*t[j]/n[j+1]
    return -1/v


def rows(n,D,rho,e,p,w,b):
    # First column is the constant term, subsequent columns L1,L2,L3.
    I=np.eye(4,dtype=int).astype(np.result_type(n,p))
    L=I[[1,2,3,0]].copy()
    Y=I.copy();Y[0]=rho*I[0]
    for j in range(3):Y[j+1]=Y[j]+p[j]*L[j]
    L[3]=(e*I[0]-Y[3])/p[3]
    h=b[:,None]*Y
    gaps=w[:,None]*L+h
    gaps[:3]-=h[1:]
    W=(n[:-1]-n[1:])@h+(n[1:]*(n[1:]-w))@L-p[3]*e*I[0]
    C=D@(n[1:,None]*L-gaps)
    return np.vstack((W,C)),Y,gaps,L


def plane(A,target):
    M=A[:,1:]
    i,j=max([(0,1),(0,2),(1,2)],key=lambda ij:abs(M[0,ij[0]]*M[1,ij[1]]-M[1,ij[0]]*M[0,ij[1]]))
    k=3-i-j
    det=M[0,i]*M[1,j]-M[1,i]*M[0,j]
    assert det!=0
    P=np.zeros((4,2),dtype=M.dtype);P[0,0]=1;P[k+1,1]=1
    Q0=np.column_stack((target-A[:,0],-M[:,k]))
    P[i+1]=(Q0[0]*M[1,j]-Q0[1]*M[0,j])/det
    P[j+1]=(Q0[1]*M[0,i]-Q0[0]*M[1,i])/det
    return P,k


def cubic(n,k,B,T,f):
    # n_0=1. The numerator of v_j has degree at most j-1 and
    # the numerator of a_j at most j here (height 1 is fixed).
    def mul(x,y):
        c=np.convolve(x,y)
        if len(c)>4:assert all(v==0 for v in c[4:])
        return np.pad(c[:4],(0,max(0,4-len(c))))
    y=np.array([1,0,0,0],dtype=B.dtype)
    a=y.copy();v=y*0
    for j in range(4):
        y=mul(B[j],y)
        v=mul(B[j],v)-(n[j+1]-n[j])*k[j]*a
        if j<3:a=mul(B[j],a)+mul(T[j],v)/n[j+1]
    return v+y/f


def invert(g,rho,f,p,target):
    n,D=media(g);e,S,W,C=target
    p=np.r_[p[:3],(S-rho)/f]
    w,k,b=sphere(n,p)
    H,Y,T,L=rows(n,D,rho,e,p,w,b)
    M,j=plane(H,np.asarray([W,C]))
    poly=cubic(n,k,Y@M,T@M,f)
    roots=np.polynomial.polynomial.polyroots(poly*100.**np.arange(4))*100.
    proposals=[]
    for v in roots:
        if abs(v.imag)>1.e-7:continue
        q=M@np.array([1.,v.real])
        y=Y@q;t=T@q;ell=L@q
        if not np.all(ell>0) or np.min(abs(y))<1.e-7:continue
        proposals.append((k/y,t,ell))
    return proposals,j,poly


def forward(c,t,g,rho=6.25):
    n,D=media(g);f=para(c,t,g)[3]
    x,p4,S,Y,h,p,w,K,L=trace(c,t,n,rho)
    k=Y*c;b=h/Y
    v=D@(n[1:]*L-t)
    target=np.array([x,rho+f*p4,S-p4*x,v])
    return n,D,f,p,w,k,b,L,target


def rat(v):
    if np.ndim(v):return np.array([Q(a)for a in v],object)
    return Q(v)


def identity(n,D,rho,p,w,k,b,L,e):
    # The measured input moments are rounded to binary64. Verify exactly
    # the algebraic identities for those rational numbers; this does not
    # replace the independent floating point checks of physical Snell rays.
    n,D,rho,p,w,k,b,L,e=map(rat,(n,D,rho,p,w,k,b,L,e))
    H,Y,T,U=rows(n,D,rho,e,p,w,b)
    a=np.array([Q(1),*L[:3]],object)
    y=Y@a;t=T@a;ell=U@a
    direct=np.array([b[0]*rho+(n[1:]**2)@ell-n[1:]@t-p[3]*e,D@(n[1:]*ell-t)])
    assert np.array_equal(H@a,direct)
    P,j=plane(H,H@a)
    assert np.array_equal(P@np.array([Q(1),L[j]],object),a)
    f=direct_f(n,k,y,t)
    A=Y@P;B=T@P
    h=cubic(n,k,A,B,f)
    for x in [L[j],Q(1),Q(31),Q(51)]:
        z=np.array([Q(1),x],object)
        score=h@np.array([1,x,x*x,x*x*x],object)
        g=(1/f-1/direct_f(n,k,A@z,B@z))*np.prod(A@z)
        assert score==g
    return j


def test(key,rho):
    c,t,g=data(key)
    n,D,f,p,w,k,b,L,target=forward(c,t,g,rho)
    eps=1.e-22j
    v=trace(c,t,n+eps*np.r_[0.,D],rho)
    v0=trace(c,t,n,rho,eps)
    v1=trace(c,t,n,rho+eps)
    dc=abs((v[2]-p[-1]*v[0]).imag/eps.imag-target[-1])
    ds=abs((v0[2]-p[-1]*v0[0]).imag/eps.imag-rho)
    dy=abs((v1[2]-p[-1]*v1[0]).imag/eps.imag)
    w0,k0,b0=sphere(n,p)
    incidence=np.max(abs(np.r_[w-w0,k-k0,b-b0]))
    H,Y,T,U=rows(n,D,rho,target[0],p,w0,b0)
    affine=np.max(abs(H@np.r_[1.,L[:3]]-target[2:]))
    col=identity(n,D,rho,p,w,k,b,L,target[0])
    trials,j,poly=invert(g,rho,f,p,target)
    assert len(trials)>0 and j==col
    err=[np.max(abs(np.r_[a-c,h-t,u-L])/(1+abs(np.r_[c,t,L])))for a,h,u in trials]
    assert min(err)<1.e-5 and max(dc,ds,dy,incidence,affine)<1.e-10
    return dict(key=key,rho=rho,momenta=p.tolist(),lengths=L.tolist(),target=target.tolist(),
       residuals=[dc,ds,dy,incidence,affine],column=col,polynomial=poly.tolist(),real_forward_roots=len(err),
       reconstruction=float(min(err)))


def run(tag='r3aplanat'):
    keys=[d['key']for d in read('runs/r3lastangle.json')]
    v=[]
    for key in keys:
        for r in [4.,5.1,6.25]:
            q=test(key,r);v.append(q)
            if r==6.25:print(key,q['real_forward_roots'],q['reconstruction'],q['target'])
    report=dict(count=len(v),exact_recoveries=len(v),four_point_identities=len(v)*4,
               residuals=np.max([q['residuals']for q in v],0).tolist(),
               reconstruction=max(q['reconstruction']for q in v),tests=v)
    print('max',report['residuals'],report['reconstruction'])
    Path('runs/'+tag+'.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':run()

