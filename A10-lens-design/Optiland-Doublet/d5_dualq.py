"""Two bilinear constraints in four coordinates of the front element.
They make any weighted Gaussian transfer fit an equality-constrained
quadratic program. Lagrangian certificates apply only to that fit.
"""
from d5_chroma import *
from d5_fcsearch import rays_rear
def quat(n):
    n=np.atleast_1d(n);N=len(n)
    # Lagrangian convention Phi + lambda_1*f_1 + lambda_2*f_2.
    # f_1=r*e-w*l-(n-1)*w*r; f_2=e-l+r*(e+w).
    A=np.zeros((N,2,2,2))
    A[:,0,0,0]=1.-n;A[:,0,0,1]=-1.;A[:,0,1,0]=1.
    A[:,1,:,0]=1.
    q=np.zeros((N,2,4,4));q[:,:,:2,2:]=.5*A;q[:,:,2:,:2]=.5*A.swapaxes(-1,-2)
    b=np.array([[0.,0.,0.,0.],[0.,1.,0.,-1.]])
    return q,b

def basis(L,Y,t,second=True):
    # t = u*h, Y = H-1 = x*h. Here w=X/u, e=Eo/u.
    n=L[:,0,1];s=n-1.;a=1./(1.+Y);b=1./t
    v=(t-Y)*a;w=Y*v*b
    z=np.column_stack([w,Y*(s+w),v,Y*(s+n*v)])
    if not second:return z
    vt=a;vy=-a*(1.+v);wt=(Y*b)**2*a;wy=b*(v+Y*vy)
    dt=np.column_stack([wt,Y*wt,vt,n*Y*vt])
    dy=np.column_stack([wy,s+w+Y*wy,vy,s+n*v+n*Y*vy])
    return z,np.stack((dy,dt),2)
def coefficients(L,params):
    u,z,B,k,F=params
    n,m=L[:,:,1].T;s=n-1.
    a=L[:,0];b=L[:,1]
    q=(a-1.)/s[:,None]
    phi=(b-1.)/(m[:,None]-1.)
    chi=(a-n[:,None])/(s[:,None]*a)
    post=1.-F*phi*(1.+z)/(B+k*z)
    bp=F+post*k*m[:,None]/b
    ap=post-bp*phi*(u-z)/B
    e=bp+ap*(B-1.)/u
    # two columns as rows [constant,coord_0,...,coord_3].
    t=np.zeros((len(L),2,3,5))
    t[:,0,:,0]=ap+e*q*u
    t[:,0,:,1]=e*q*chi*u
    t[:,0,:,2]=-ap*q*chi
    t[:,1,:,0]=e
    t[:,1,:,3]=e*(1.+chi)+ap*n[:,None]/(a*u)
    t[:,1,:,4]=-ap*chi/u
    return t
def system(L,obj,z0=None,damp=0.,focus=0.,center=True):
    # Fit changes relative to the reference transfer. Both centroid
    # subtraction and the common axial shift here affect the proxy only.
    C=coefficients(L,obj['Y'])
    C[:,:,:,0]-=obj['aa'].T
    f=obj.get('f',101.)
    q=np.tan(np.arange(3)*np.pi/120.)
    w=[6.25/np.sqrt(2.),f*np.linalg.norm(q)/np.sqrt(3.)]
    if center:C[:,0]-=C[:,0].mean(axis=1,keepdims=True)
    C[:,1]-=C[:,1].mean(axis=1,keepdims=True)
    C*=np.array(w)[None,:,None,None]*(50./np.sqrt(3.))
    row=C.reshape(-1,6,5)
    if damp:
        assert z0 is not None
        scale=np.array([1.,1.,.3,.25])*float(damp)
        p=np.broadcast_to(np.eye(4)*scale[None,:],(len(L),4,4))
        q=np.concatenate(((-z0*scale[None,:])[:,:,None],p),axis=2)
        row=np.concatenate([row,q],axis=1)
    return row
def normal(C):
    m=C.transpose(0,2,1)@C
    return m[:,1:,1:],m[:,1:,0],m[:,0,0]
def merit(C,z):
    d=np.einsum('nij,nj->ni',C[:,:,1:],z)+C[:,:,0]
    return np.sum(d*d,1)
def inj(L,obj,x):
    n=L[:,0,1];s=n-1.
    u,z,B,k,A=obj['Y']
    Y=np.full(len(L),obj['source'][0]*obj['source'][5])
    t=np.full(len(L),obj['source'][0]*u)
    return np.column_stack([Y,t])
def aslens(L,obj,c,f):
    u,z,B,k,A=obj['Y'];n,m=L[:,:,1].T
    Y,t=c.T;h=t/u;x=Y/h;v=(1.+t)/(1.+Y)
    g=(B-1.-Y)/u
    # Physical d-line curvature scale, compatible with d4_native.
    shape=np.column_stack([-x/(n-1.),(v*x-u)/(1.-n),(u-z)/(m-1.)/B])*(100./f)
    return np.column_stack([shape,h*n*f*.1,g*f*.1,k*m*f*.1,np.tile([0.,.5,f-100.],(len(c),1))])
def primal(C,L,start,iterations=22,bounds=None):
    c=start.copy();y,t=c.T;N=len(c)
    gamma=np.full(N,.002);accept=np.zeros(N,int)
    M=C[:,:,1:]
    value=merit(C,basis(L,y,t,False))
    for j in range(iterations):
        z,Jac=basis(L,y,t)
        d=np.einsum('nij,nj->ni',M,z)+C[:,:,0]
        J=M@Jac
        G=J.transpose(0,2,1)@J
        b=np.einsum('nji,nj->ni',J,d)
        A=G[:,0,0]*(1.+gamma)+1.e-17
        D=G[:,1,1]*(1.+gamma)+1.e-17
        B=G[:,0,1]
        det=A*D-B*B
        dy=(B*b[:,1]-D*b[:,0])/det
        dt=(B*b[:,0]-A*b[:,1])/det
        scale=np.maximum(1.,np.maximum(abs(dt/t),abs(dy/(1.+y)))/.6)
        yy=y+dy/scale;tt=t+dt/scale
        if bounds is not None:
            low,hi=bounds
            yy=np.clip(yy,low[:,0],hi[:,0]);tt=np.clip(tt,low[:,1],hi[:,1])
            wall=(yy<=low[:,0])|(yy>=hi[:,0])
            tt[wall]=t[wall]+np.clip(((-b[:,1]-B*(yy-y))/D)[wall],-.55*abs(t[wall]),.55*abs(t[wall]))
            tt=np.clip(tt,low[:,1],hi[:,1])
        cost=merit(C,basis(L,yy,tt,False))
        ok=cost<value
        y[ok]=yy[ok];t[ok]=tt[ok];value[ok]=cost[ok];accept+=ok
        gamma=np.clip(gamma*np.where(ok,.23,7.),1.e-13,1.e9)
    return c,value,accept
def primal_dual(C,L,c):
    H,g,offset=normal(C)
    z=basis(L,*c.T,False)
    q,b=quat(L[:,0,1])
    J=2.*np.einsum('nkij,nj->nki',q,z)+b[None,:,:]
    grad=np.einsum('nij,nj->ni',H,z)+g
    K=J@J.transpose(0,2,1)
    K[:,[0,1],[0,1]]+=1.e-22
    lam=-2.*np.linalg.solve(K,(J@grad[:,:,None]))[:,:,0]
    A=H+np.einsum('nk,nkij->nij',lam,q)
    G=g+.5*(lam@b)
    w=np.linalg.eigvalsh(A)
    d=G+np.einsum('nij,nj->ni',A,z)
    r=np.linalg.norm(d,axis=1)
    eq=np.einsum('ni,nkij,nj->nk',z,q,z)+z@b.T
    fit=merit(C,z)
    # Diagnostic algebraic estimate. Exact PSD and lower bounds are
    # checked separately in rationals on selected examples.
    bound=fit+np.sum(eq*lam,1)-r**2/np.maximum(w[:,0],1.e-100)
    return dict(c=c,z=z,mu=lam,merit=fit,ev=w[:,0],res=r,eq=eq,bound=bound)
def scene(key):
    x,gl,side,t,obs=seeds(key)
    obj=rays_rear(x,gl,side,t);obj['f']=x[8]+100.
    return x,gl,obj
def test(tag='d5_dualq',key='d5_bestApex',count='8000',seed='5744'):
    tic=time.monotonic();rng=np.random.default_rng(int(seed))
    x,gl,obj=scene(key)
    pa=pairs(1 if obj['Y'][0]>0 else -1)
    j=rng.choice(len(pa),int(count),replace=False)
    I=pa[j];L=G[I]
    start=inj(L,obj,x)
    # Independent coefficient check on a variety of front shapes.
    c=start+rng.uniform([-.3,-.45],[.15,.5],start.shape)
    z,jac=basis(L,*c.T)
    q,b=quat(L[:,0,1])
    eq=np.einsum('ni,nkij,nj->nk',z,q,z)+z@b.T
    C=coefficients(L,obj['Y'])
    X=aslens(L,obj,c,obj['f'])
    _,m,_=spectral_matrices(X,L)
    err=np.max(abs(C[:,:,:,0]+np.einsum('nhij,nj->nhi',C[:,:,:,1:],z)-m.transpose(0,2,1)))
    der=[]
    for v in range(2):
        a=c.astype(complex);a[:,v]+=1.e-17j
        der.append(np.max(abs(jac[:,:,v]-basis(L,*a.T,False).imag/1.e-17)))
    assert err<1.e-10 and np.max(abs(eq))<1.e-10 and max(der)<1.e-9
    rows=[];saved={}
    for d in [0.,.0005,.003,.02,.1]:
        W=system(L,obj,basis(L,*start.T,False),d)
        c,score,steps=primal(W,L,start)
        stats=primal_dual(W,L,c)
        ok=(stats['ev']>0.)&(score-stats['bound']<1.e-9)
        A=aslens(L,obj,c,obj['f'])
        near=(np.abs(c[:,0]-start[:,0])<.5)&(c[:,1]>0.)&(A[:,4]>=0.)
        row=dict(d=d,count=len(c),psd=int(sum(stats['ev']>0.)),success=int(sum(ok)),
            near=int(sum(near)),nearpsd=int(sum(near&ok)),quantiles=np.quantile(score,[0.,.25,.5,.95]).tolist(),
            grad=np.quantile(stats['res'],[.25,.5,.9]).tolist(),time=time.monotonic()-tic)
        rows.append(row)
        print(d,row['psd'],row['success'],row['near'],row['nearpsd'],row['quantiles'][:3],flush=True)
        if d in (.003,.1):
            ids=np.unique(np.r_[np.flatnonzero(ok&near)[:8],np.argsort(np.where(ok&near,score,np.inf))[:8]])
            for k in ('c','mu','merit','bound','ev'):saved[str(d)+'_'+k]=stats[k][ids]
            saved[str(d)+'_pairs']=I[ids]
    np.savez_compressed('runs/'+tag+'.npz',**saved)
    out=dict(key=key,seed=int(seed),inputs=int(count),equation=float(np.max(abs(eq))),matrix=float(err),deriv=list(der),
         response=obj['Y'].tolist(),source=obj['aa'].tolist(),start=start[0].tolist(),results=rows,elapsed=time.monotonic()-tic)
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
