"""Focus-constrained multiplicative sections at fixed four shape
ratios. The fifth variable is v=t2*c2/m, the sixth C=f*c2.
A choice of v makes all powers affine in C. A choice of C gives
rational powers with the same affine height denominator in v."""
from d5_subsets import *
def prepare(L,R):
    R,H,l,W=np.broadcast_to(R,(len(L),4)).T[:,:,None]
    N,M=L[:,0],L[:,1];d=M[:,1:2]-1.
    x=-(N-1.)*R;h=1.+H*x/N
    U=x+(N-1.)*h;B=h+W*U;Z=U-(M-1.)*l*B
    return h,U,B,Z,Z*M[:,1:2]/M,(M-1.)/d
def read_power(pre,C,v):
    h,U,B,Z,T,r=pre
    a=B+T*np.asarray(v).reshape(-1,1)
    p=r*a/a[:,1:2]
    p=p+np.asarray(C).reshape(-1,1)*(Z[:,1:2]*p-Z)
    return a,p
def geometry_cv(L,R,C,v):
    rho,H,la,W=np.broadcast_to(R,(len(L),4)).T
    n,m=L[:,:,1].T
    h,U,B,Z,T,r=prepare(L,R)
    z=Z[:,1]*C;k=v/C;A=B[:,1]+v*Z[:,1]
    return np.column_stack([H/(n*C),W/C,k,z,A,rho*C,C,la*C,-(1.+z)/(A*(m-1.)),B[:,1]])
def cv6(L,R,C,v):
    rho,H,la,W=np.broadcast_to(R,(len(L),4)).T
    n,m=L[:,:,1].T;h,U,B,Z,T,r=prepare(L,R)
    u=U[:,1];b=B[:,1];a=b+v*Z[:,1]
    return np.column_stack([C*u,C*u*h[:,1],u*H/n,C*u*b,u*v,a])
def split_pre(pre,ix):
    return tuple(a[ix]for a in pre)
def fc_value(A,P,f):
    return f*(A[:,0]*P[:,2]-A[:,2]*P[:,0])/(P[:,0]*P[:,2])
def outer(a,b):
    return np.einsum('ri,rj->rij',a,b)
def fc_coeff(pre,s,f,which='C',offset=0.,limit=.1):
    # Return two polynomials. A feasible point is on or between the
    # boundaries only when their product is nonpositive and no pole
    # is present. Uses a physical FC offset and radius in millimetres.
    h,U,B,Z,T,r=pre
    bd=B[:,1:2];zd=Z[:,1:2];a=np.asarray(s).reshape(-1,1)
    if which=='C':
        A=B+T*a
        p=r*A/A[:,1:2]
        P=np.stack([p,zd*p-Z],axis=2)
        D=A[:,0:1]*P[:,2]-A[:,2:3]*P[:,0]
        D=np.column_stack([D,np.zeros(len(B))])
    elif which=='v':
        A=np.stack([B,T],axis=2)
        P=((1.+a*zd)*r)[:,:,None]*A-(a*Z)[:,:,None]*A[:,1:2]
        D=mul(A[:,1],add(mul(A[:,0],P[:,2]),-mul(A[:,2],P[:,0])))
    else:raise ValueError(which)
    Y=mul(P[:,0],P[:,2])
    d=np.broadcast_to(f,(len(B),))[:,None]*D
    F=add(d,-mul(np.broadcast_to(offset+limit,(len(B),)),Y))
    G=add(d,-mul(np.broadcast_to(offset-limit,(len(B),)),Y))
    return F,G,P,D,Y
def polynomial(a,x):
    return dotpoly(a,x)
def independent_cv(L,R,C,v):
    # The actual rear plane and both focal lengths from sequential
    # refraction, with the last surface fixed by the d line.
    X=geometry_cv(L,R,C,v)
    c1,c2,c3,c4=X[:,5:9].T;t,g,k=X[:,:3].T
    N,M=L[:,0],L[:,1]
    x=-(N-1.)*c1[:,None];h=1.+x*(t*L[:,0,1])[:,None]/N
    u=x+(N-1.)*c2[:,None]*h;B=h+g[:,None]*u
    z=u-(M-1.)*c3[:,None]*B;A=B+z*(k*L[:,1,1])[:,None]/M
    P=-z-(M-1.)*c4[:,None]*A
    return A,P
def check(tag='d5_strips',num='16000'):
    X,I=archived(int(num));L=G[I];f=X[:,8]+100.;C=f*X[:,1]/100.;v=X[:,5]*10.*C/(f*L[:,1,1])
    R=normalized(X)
    valid=(abs(C)>1.e-4)&(abs(C)<32.)&np.all(np.isfinite(R),axis=1)&(np.max(abs(R),1)<100.)
    X,I,L,f,C,v,R=[p[valid]for p in [X,I,L,f,C,v,R]]
    A,P=independent_cv(L,R,C,v)
    pre=prepare(L,R);a,p=read_power(pre,C,v)
    data=dict(count=len(L),test={})
    for k,obs,ref in [('height',a,A),('power',p,P),('focal',fc_value(a,p,f),fc_value(A,P,f)),
                ('cone',cv6(L,R,C,v),encode(X,L)[:,:6])]:
        err=abs(obs-ref)/(1.+abs(ref));q=np.quantile(err,[.5,.99,.999,1.])
        print(k,q,flush=True);data['test'][k]=q.tolist()
        assert q[1]<1.e-8
    for name,s,x in [('C',v,C),('v',C,v)]:
        F,R0,M,D,Y=fc_coeff(pre,s,f,name)
        rhs=dotpoly(Y,x)
        fc0=f*dotpoly(D,x)/rhs
        err=abs(fc0-fc_value(A,P,f))/(1.+abs(fc_value(A,P,f)))
        passed=(dotpoly(F,x)*dotpoly(R0,x)<=0.)
        true=abs(fc_value(A,P,f))<=.1
        bad=np.where(passed!=true)[0];tol=np.max(abs(abs(fc_value(A,P,f)[bad])-.1),initial=0.)
        print(name,F.shape,np.quantile(err,[.5,.99,.999,1.]),sum(true),len(bad),tol,flush=True)
        data['test'][name]=dict(degree=F.shape[1]-1,error=np.quantile(err,[.5,.99,.999,1.]).tolist(),
          passed=int(sum(true)),different=int(len(bad)),margin=float(tol))
        assert np.quantile(err,.99)<1.e-7 and tol<1.e-7
    Path('runs/'+tag+'.json').write_text(json.dumps(data,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
