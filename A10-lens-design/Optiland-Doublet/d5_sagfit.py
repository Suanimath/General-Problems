"""Joint spectral and geometrical proposals at a fixed dimensionless shape.
The score used in solve() generates initial proposals. Only actual 3D
bundles enter next-stage selection. No conclusion from failure to seed.
"""
from d5_sagcoma import *
import d5_sixsearch as charts
import d5_sizegrid as size
import d5_fit as ref
def tables(L,geom,goal,nom,f,beta=1.):
    # p(C)+q(C)T denotes the two-dimensional scaling and shape map.
    M=core0(L,geom);B,b,Z,v,S,Q,D,E=M
    m=L[:,1,1];m2=m*m;Z2=Z*Z;Z3=Z*Z2
    t=1./(m2*(m-1.)**2)
    L0=m2*m*t;L1=(m+m2)*Z*t;L2=Z2*t
    h=np.column_stack([m*L0,m*L1+Z*L0,m*L2+Z*L1,Z*L2-Z3/m2])
    ps=h*B[:,None];ps[:,3]+=S
    pq=h*b[:,None];pq[:,3]+=Q
    pq[:,1:4]-=np.column_stack([m2,(m+1.)*Z,Z2])/(m*(m-1.))[:,None]
    ps[:,0]-=np.broadcast_to(goal,(len(B),2))[:,0]
    pq[:,1]-=np.broadcast_to(goal,(len(B),2))[:,1]
    tmp=np.column_stack([L0,L1,L2])
    qs=Z[:,None]*tmp;qq=v[:,None]*tmp
    F,U,_,_=plane(L,geom)
    A=F.copy();A[:,:,0]-=np.broadcast_to(nom,(len(B),3,2))[:,:,0]
    D=U.copy();D[:,:,1]-=np.broadcast_to(nom,(len(B),3,2))[:,:,1]
    c=action
    mat=np.empty((len(B),6,5));mat.fill(0.)
    gain=np.zeros((len(B),6,4))
    # proxy weights in square-root judge score units including 1/3 for colours.
    mat[:,0,1:]=ps;mat[:,1,:4]=pq
    gain[:,0,1:]=qs;gain[:,1,:3]=qq
    a=colors@A;j=colors@D
    mat[:,2:4,1:3]=a[:,:,:2];mat[:,4:6,:2]=j[:,:,:2]
    gain[:,2:4,1]=a[:,:,2];gain[:,4:6,0]=j[:,:,2]
    w=np.array([coef[0]/(2*f*f),coef[1]/(2*f),coef[4]*beta,coef[5]*beta,coef[6]*beta*f,coef[7]*beta*f])
    return mat,gain,w,M
def residual(P,Q,index,C,T):
    a,b=P[index],Q[index]
    v=a[:,:,-1]
    for j in range(3,-1,-1):v=a[:,:,j]+T[:,None]*b[:,:,j]+C[:,None]*v
    return v/C[:,None]
def conv(a,b):
    # Batch of univariate polynomials. Inner product when a,b have several rows.
    if a.ndim==2:a=a[:,None,:];b=b[:,None,:]
    n=a.shape[0];r=a.shape[-1];k=b.shape[-1]
    p=np.zeros((n,r+k-1))
    mat=a.transpose(0,2,1)@b
    for j in range(r):p[:,j:j+k]+=mat[:,j,:]
    return p
def pve(p,c):
    a=p[:,-1].copy()
    for j in range(p.shape[-1]-2,-1,-1):a=a*c+p[:,j]
    return a
def minpoly(mat,gain,w):
    # Eliminate T in the weighted least-squares projection. The highest
    # two coefficients of ||p||²||q||²-(p.q)² vanish. Use the squared
    # minors directly to avoid cancellation at high degrees.
    p=mat*w[None,:,None];q=gain*w[None,:,None]
    b=conv(p,q);h=conv(q,q)
    N=np.zeros((len(p),13))
    for i in range(5):
        for j in range(i+1,6):
            a=conv(p[:,i],q[:,j])[:,:7]-conv(p[:,j],q[:,i])[:,:7]
            N+=conv(a,a)
    D=conv(N*(np.arange(13)-2.),h)-conv(N,h*np.arange(7))
    return D,b,h,N
def mixed(p,q,v,w):
    # Match one scale-weighted Seidel component and one colour component.
    # Remove the common C in the two axial equations before taking minors.
    def combo(u,x):
        a,b=x[:,u[0],u[1]:u[1]+u[2]],x[:,u[3],u[4]:u[4]+u[2]]
        return a*u[5][:,None]+b*u[6][:,None]
    a=combo((0,1,4,1,0,*v),p)
    b=combo((0,1,3,1,0,*v),q)
    r=combo((2,1,2,4,0,*w),p)
    s=combo((2,1,1,4,0,*w),q)
    return a*s-conv(b,r)
def solve(L,geom,goal,nom,f,method='joint',low=.12,high=17.):
    kind,*args=method.split(':')
    factor=float(args[0]) if args else 1.
    p,q,w,M=tables(L,geom,goal,nom,f,factor)
    m=L[:,1,1];B,b,Z,v=M[:4];o=np.ones_like(B);nil=0.*o
    eq=None
    if kind=='joint':
        eq,_,_,_=minpoly(p,q,w)
    elif kind=='seidel':eq=cubic(M,m,goal)
    elif kind in ('sfc','qfc','sfy','qfy','sorth','qorth','both','sor','qor'):
        axes=(nil,o) if kind.startswith('q') else (o,nil)
        hue=(o,nil)
        if kind.endswith('fy'):hue=(nil,o)
        if kind.endswith('orth'):hue=(v,-Z)
        if kind.endswith('or'):hue=(Z,v)
        if kind=='both':axes=(v,-Z);hue=(Z,v)
        eq=mixed(p,q,axes,hue)
    else:raise ValueError(method)
    i,j,C=proots(eq,low,high)
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        # Either solve the inverse two rows or least-squares fit all six rows.
        wv=w
        if kind=='seidel':wv=w*np.array([1,1,0,0,0,0])
        z0=residual(p,q,i,C,np.zeros_like(C))
        z1=q[i,:,3]
        for b0 in [2,1,0]:z1=z1*C[:,None]+q[i,:,b0]
        z1/=C[:,None]
        if kind not in ('joint','seidel'):
            def comb(z):
                return np.column_stack([axes[0][i]*z[:,0]+C*axes[1][i]*z[:,1],hue[0][i]*z[:,2]+C*hue[1][i]*z[:,4]])*np.array([1.,1000.])
            u=comb(z0);r=comb(z1)
        else:u=z0*wv;r=z1*wv
        T=-np.sum(u*r,1)/np.sum(r*r,1)
        Y=fromct(L[i],geom[i],B[i],Z[i],C,T)
        dz=z0+z1*T[:,None]
        metric=((dz*w)**2).sum(1)
        err=np.max(abs(u+T[:,None]*r),axis=1)
        if kind=='joint':
            err=abs(np.sum((u+T[:,None]*r)*r,axis=1))/(1.+np.sum(r*r,1))
        return i,j,Y,metric,err
def grid(d,I,ids,method,group,cap,slot=-1):
    kind,policy=method.split('|')
    if policy=='fc':
        a,s=size.grid(d,I,ids,kind,group,cap,slot)
        return (*a[:-1],np.column_stack((a[-1],np.zeros(len(a[0]))))),s
    material=G[I];g=geometry(d,material,kind,ids)
    goal=direct(d['x'],d['L'])[0];nom=d['mat']
    if policy.startswith('zero-'):
        goal=goal*0.;nom=np.tile([0.,1.],(3,1));policy=policy[5:]
    assert d['stage']==1.
    i,j,Y,pred,res=solve(material,g,goal,nom,d['f'],policy)
    with np.errstate(all='ignore'):
        ok=viable(Y,I[i],d['f'])
        valid=ok&np.isfinite(res)&(res<1.e-6)&np.isfinite(pred)
    ix=i[valid];X=recover(Y[valid],I[ix],d['f'])
    slotv=np.where(X[:,0]>=0.,10,0).astype(np.int32) if slot<0 else np.full(len(ix),slot,np.int32)
    R=assess0(X,I[ix],slotv,2,4)
    alive=R[:,0]<1.e8
    stat=np.array([len(I),len(i),sum(ok),sum(np.bincount(i[ok],minlength=len(I))>1),len(X),alive.sum(),
         sum(alive&(R[:,2]>-1.e-7)),sum(R[:,0]<.005),sum(alive&(R[:,1]<.0043))],int)
    meta=np.column_stack([ids[ix],g[ix,2:],j[valid],res[valid],g[ix,:2],Y[valid,9],pred[valid]])
    return keep((X,I[ix],slotv,np.full(len(ix),group),R,meta),cap),stat
def run(tag='d5_sagA',keys='d5_bestApex,mix2',sample='6144',cap='42',seed='23478',
        modes='fixed|fc,fixed|seidel,fixed|sfc,fixed|qfc,fixed|sfy,fixed|qfy,fixed|sorth,fixed|qorth,fixed|joint,power|joint,lens|joint,slope|joint',slot='-1',exclude='1',order='0'):
    prev=charts.grid
    try:
        charts.grid=grid
        charts.run(tag,keys,sample,cap,seed,modes,slot,exclude,order)
    finally:charts.grid=prev
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
