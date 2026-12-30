"""Fit both rear surfaces, air space and thickness at once. Use actual
paraxial wavelengths and a rank-one difference identity at the d line.
All input lengths are in d-line EFL. z is the momentum in the rear lens.
"""
from d5_sagfit import *
import d5_fulld as fd
def lens1(x,L):
    x=np.atleast_2d(x)
    f=x[:,8]+100.
    return np.column_stack([x[:,:2]*f[:,None]*.01,x[:,3]*10./(f*L[:,0,1])])
def mono(x,I):
    x=np.atleast_2d(x);I=np.atleast_2d(I);f=x[:,8]+100.
    s,q,d,e=action.moments(x,I)[0][:,:4].T
    return np.column_stack([-2.*f*f*s,-2.*f*q,-e,e-2.*d])
def inputs(L,P):
    # Front surfaces only. h,g are the columns of the first lens,
    # u,v the outgoing momenta in the air gap. No division by u.
    n,m=L[:,:,1].T;c1,c2,t=P.T
    x=-(n-1.)*c1
    h=1.+t*x
    u=x+(n-1.)*c2*h;v=1.+(n-1.)*c2*t
    W=-x/n**2;Y=h*(x/n**2-u)
    a=x+n*c2*h;b=1.+n*c2*t
    S=W*c1*c1+Y*a*a;Q=W*c1+Y*a*b;E=W+Y*b*b
    Pet=(n-1.)*(c1-c2)/n
    return np.column_stack([n,m,h,u,v,S,Q,E,Pet])
def state(L,P,goal):
    n,m,h,u,v,S,Q,E,Pet=inputs(L,P).T
    s,q,e,p=np.broadcast_to(goal,(len(P),4)).T
    s=s-S;q=q-Q;e=e-E;p=p-Pet
    det=s*e-q*q
    r=u*q-v*s
    inv=1./(m*m*(m-1.)**2)
    t0=r+m**3*(u**3+1.)*inv
    t1=m*(m*m+m+1.)*(1.-u*u)*inv
    t2=(m*m+m+1.)*(1.+u)*inv
    return np.column_stack([n,m,h,u,v,s,r,det,p,inv,t0,t1,t2,q])
def add(*args):
    # Sum scalar polynomials, constants can also be length-N vectors.
    a=[v[:,None]if v.ndim==1 else v for v in args]
    l=max(x.shape[1]for x in a)
    y=np.zeros((len(a[0]),l),dtype=np.result_type(*a))
    for x in a:y[:,:x.shape[1]]+=x
    return y
def mul(*args):
    p=args[0]
    for q in args[1:]:
        if p.ndim==1:p=p*q if q.ndim==1 else p[:,None]*q
        elif q.ndim==1:p=p*q[:,None]
        else:p=conv(p,q)
    return p
def terms(K,center):
    n,m,h,u,v,s,r,det,p,i,t0,t1,t2,_=K.T
    o=np.ones(len(K));z=np.column_stack([o*center,o])
    b=add(m,z);a=add(m*u,-z);L=add(u,-z);j=add(o,z)
    D=mul(i,add(m*m*u,-z));hb=mul(i,add(m*m,z),b)
    T=np.column_stack([t0+center*(t1+center*t2),t1+2.*center*t2,t2])
    W=add(mul(m*u,T),-mul(a,r))
    J=add(mul(z,T),mul(a,hb,j))
    k0=add(T,mul((m-1.)*(u+1.),hb))
    return z,L,D,hb,T,W,J,k0,j,b
def poly(K,center=-1.,variant='ast'):
    n,m,h,u,v,s,r,det,p,i,t0,t1,t2,q=K.T
    z,L,D,hb,T,W,J,k0,j,b=terms(K,center)
    A=add(mul(det,J),-mul(m*m,D,L,T,T))
    B=add(mul(s*p,J),-mul(1./m,W,add(mul(z,T),mul(m*(1.+u),hb,j))))
    if variant=='ast':return A
    if variant=='pet':return B
    if variant=='d':return add(A,B)
    if variant=='sum':return add(A,.5*B)
    if variant=='mer':return add(A,B/3.)
    raise ValueError(variant)
def evaluate(K,P,z):
    n,m,h,u,v,s,r,det,p,i,t0,t1,t2,q=K.T
    c1,c2,t=P.T
    a=m*u-z;b=m+z;L=u-z
    T=t0+z*(t1+z*t2)
    W=m*u*T-a*r
    D=(m*m*u-z)*i;hb=(m*m+z)*b*i
    J=z*T+a*hb*(1.+z);k0=T+(m-1.)*(1.+u)*hb
    B=s*L/W;k=s*k0/(W*hb*b)
    A=B+k*z
    g=(B-h)/u
    c3=W/((m-1.)*s);c4=-(one_z(z))/(A*(m-1.))
    H=(det*J-m*m*D*L*T*T)/(J*s)
    Y=(s*p*J-W*(z*T+m*(1.+u)*hb*(1.+z))/m)/(J*s)
    return np.column_stack([t,g,k,z,A,c1,c2,c3,c4,B]),np.column_stack([H,Y])
def one_z(z):return 1.+z
def dotpoly(P,c):
    n=len(c);r=np.zeros(n,dtype=np.result_type(P,c))
    for j in range(P.shape[1]-1,-1,-1):r=r*c+P[:,j]
    return r
def spectral(K,P,L,center=-1.):
    # Each of the three (axial, lateral) rows has a common denominator
    # u W H b. Work on the F/d/C sensor row at distance A, not a
    # separate sensor for each colour.
    n,m,h,u,v,s,r,det,p,i,t0,t1,t2,q=K.T
    z,Ld,D,hb,T,W,J,k0,j,b=terms(K,center)
    den=mul(u,W,hb)
    c1,c2,t=P.T
    r0=np.zeros((len(K),3,2,5))
    for l in range(3):
        N,M=L[:,0,l],L[:,1,l]
        U=-(N-1.)*c1;Y=t*n/N
        B=1.+Y*U;U=U+(N-1.)*c2*B;V=1+(N-1.)*c2*Y
        dM=(M-1.)/(m-1.);b1=(m-M)/(m-1.)
        for k,(a0,u0) in enumerate([(B,U),(Y,V)]):
            A=add(mul(u*a0-h*u0,W),mul(s*u0,Ld))
            # A/(u W) is that basis ray's height before surface 3.
            Z=add(s*u*u0,-mul(dM,A))
            y=add(mul(hb,add(mul(1.-dM*(1.+u),A),mul(u*s*u0,Ld))),
                  mul(b1/M,k0,Z))
            r0[:,l,k]=y
    return r0,den
FC_WEIGHTS={'fc':[1,0,-1],'blue':[1,-1,0],'red':[0,1,-1],'sec':[1,-2,1]}
def blend(K,P,L,target,center,kind):
    w,mode=kind.split(':')
    O,R=spectral(K,P,L,center)
    A=O-np.broadcast_to(target,(len(L),3,2))[:,:,:,None]*R[:,None,None,:]
    j=0 if mode=='x' else 1
    return np.einsum('nkj,k->nj',A[:,:,j],FC_WEIGHTS[w])
def solve_rank(L,P,goal,kind='ast',target=None,low=-14.,high=14.,center=-1.):
    K=state(L,P,goal)
    eq=blend(K,P,L,target,center,kind)if ':'in kind else poly(K,center,kind)
    i,j,r=proots(eq,low-center,high-center)
    z=r+center
    with np.errstate(all='ignore'):
        Y,dev=evaluate(K[i],P[i],z)
    return i,j,Y,dev
def verify(tag='d5_rankBack',num='12000'):
    x,I,_,_=pools()
    sel=np.random.default_rng(1704).choice(len(x),min(len(x),int(num)),replace=False)
    a,i,s=load('d5_bestApex');x=np.vstack([a,x[sel]]);I=np.vstack([i,I[sel]])
    L=G[I];f=x[:,8]+100.;P=lens1(x,L);goal=mono(x,I)
    mat,target,_=spectral_matrices(x,L)
    z=mat[:,1];K=state(L,P,goal);y,dev=evaluate(K,P,z)
    phys=recover(y,I,f)
    err=np.max(abs(phys[:,:6]-x[:,:6])/(1.+abs(x[:,:6])),axis=1)
    O,R=spectral(K,P,L)
    comp=np.empty_like(target)
    for j in range(3):
        for t in range(2):comp[:,j,t]=dotpoly(O[:,j,t],1.+z)/dotpoly(R,1.+z)
    d=np.max(abs(target-comp),axis=(1,2))
    score=np.max(abs(dev)/(1.+abs(goal[:,2:])),axis=1)
    cfg=dict(count=len(x),seed=1704,goal=goal[0].tolist(),anchor=K[0].tolist(),z=float(z[0]),methods=[])
    for name,e in [('geometry',err),('mono',score),('spec',d)]:
        row=np.quantile(e,[.5,.9,.99,.999,1.])
        print(name,row, e[0],flush=True)
        assert row[2]<1.e-6 and e[0]<1.e-9
        cfg[name]=row.tolist()
    for kind in ['ast','pet','d','sum','mer','fc:x','fc:y','sec:x','red:y']:
        i,j,Y,t=solve_rank(L,P,goal,kind,target)
        p=recover(Y,I[i],f[i]);diff=np.max(abs(p[:,:6]-x[i,:6])/(1.+abs(x[i,:6])),axis=1)
        best=np.full(len(x),np.inf);np.minimum.at(best,i,diff)
        zz=np.quantile(best,[.5,.9,.99,.999,1.])
        rep=dict(kind=kind,quantiles=zz.tolist(),total=len(i),accurate=int(sum(best<1.e-7)),
          ref=float(best[0]),branches=Y[i==0,3].tolist())
        print(kind,len(i),zz,best[0],rep['branches'],flush=True)
        assert zz[2]<1.e-6 and best[0]<1.e-7
        cfg['methods'].append(rep)
    Path('runs/'+tag+'.json').write_text(json.dumps(cfg,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
