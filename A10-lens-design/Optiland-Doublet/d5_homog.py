"""Exact linear two-parameter spectral model at fixed dimensionless
front shape (c1/c2,t1*c2,c3/c2,g*c2). C=c2, T=C*k*(m+z).
H, g and T are normalized by f or C as documented in D5_AIR.md.
"""
from d5_sixsearch import *
def normalized(x):
    x=np.atleast_2d(x)
    return np.column_stack((x[:,0]/x[:,1],x[:,1]*x[:,3]*.1,shape0(x)))
def plane(L,geom):
    # Paraxial sensor outputs for the two entrance columns are
    # O=O0+Oc*C+Ot*T and I=(I0+Ic*C+It*T)/C.
    rho,h,la,w=np.broadcast_to(geom,(len(L),4)).T[:,:,None]
    N,M=L[:,0],L[:,1]
    m=M[:,1:2]
    q=(M-1.)/(m-1.);dm=(M-m)/(m-1.);d=dm/M
    s=N-1.;P=(M-1.)*la
    a=1.+w*s;e=s-P*a
    b=w+a*h/N;v=1.-P*w+e*h/N
    A=a-b*(s*rho)
    z=e-v*(s*rho)
    B=A[:,1:2];r=z[:,1:2]
    F=np.stack([-dm*A,B*z-q*r*A,-d*z],2)
    U=np.stack([-dm*b,B*v-q*r*b,-d*v],2)
    return F,U,B[:,0],r[:,0]
def fromct(L,geom,B,ratio,C,T):
    rho,h,la,w=np.broadcast_to(geom,(len(L),4)).T
    n,m=L[:,:,1].T
    with np.errstate(all='ignore'):
        z=C*ratio;k=T/(C*(m+z))
        A=B+k*z
        c4=-(1.+z)/(A*(m-1.))
        return np.column_stack((h/(n*C),w/C,k,z,A,C*rho,C,C*la,c4,T))
def equations(F,U,target,spec='fc'):
    t=np.broadcast_to(target,(len(U),3,2))
    # F and U first coefficients already absorb the d-line reference.
    a=F.copy();b=U.copy()
    a[:,:,0]-=t[:,:,0];b[:,:,1]-=t[:,:,1]
    weight=dict(fc=(1.,0.,-1.),blue=(1.,-1.,0.),red=(0.,1.,-1.),second=(1.,-2.,1.))
    def col(w,u):
        return np.sum(u*np.array(weight[w])[None,:,None],axis=1)
    if spec=='lat':return b[:,0],b[:,2]
    if spec=='ax':return a[:,0],a[:,2]
    x,y=spec.split('+') if '+'in spec else (spec,spec)
    return col(x,a),col(y,b)
def ctsolve(a,b):
    det=a[:,1]*b[:,2]-a[:,2]*b[:,1]
    with np.errstate(all='ignore'):
        C=(a[:,2]*b[:,0]-a[:,0]*b[:,2])/det
        T=(a[:,0]*b[:,1]-a[:,1]*b[:,0])/det
    return C,T,det
def hominv(L,geom,target,spec='fc'):
    F,U,B,r=plane(L,geom)
    a,b=equations(F,U,target,spec)
    C,T,det=ctsolve(a,b)
    y=fromct(L,geom,B,r,C,T)
    return y,det
def check(tag='d5_hominv',count='24000'):
    x,I,_,_=pools()
    ids=np.flatnonzero(abs(x[:,1])>.1)
    ids=np.random.default_rng(8217).choice(ids,min(len(ids),int(count)),replace=False)
    a,b,ss=load('d5_bestApex')
    x=np.vstack((a,x[ids]));I=np.vstack((b,I[ids]))
    L=G[I];geom=normalized(x)
    P,nom,_=spectral_matrices(x,L)
    F,U,B,r=plane(L,geom)
    f=x[:,8]+100.
    C=x[:,1]*f*.01
    T=C*P[:,3]*(L[:,1,1]+P[:,1])
    w=np.column_stack((np.ones(len(C)),C,T))
    pred=np.stack((np.einsum('nri,ni->nr',F,w),np.einsum('nri,ni->nr',U,w)/C[:,None]),axis=2)
    err=np.abs(pred-nom)/(1.+abs(nom));print('forward',len(x),err.max(),flush=True)
    assert err.max()<1.e-8
    R=[]
    for kind in ('fc','blue','red','fc+blue','fc+second','lat','ax'):
        y,d=hominv(L,geom,nom,spec=kind)
        z=recover(y,I,f)
        E=abs(z[:,:6]-x[:,:6])/(1.+abs(x[:,:6]))
        per=np.quantile(E.max(1),[0,.5,.95,.99,.999,1.])
        print(kind,per,'err',E[0].max(),'det',d[0],flush=True)
        assert per[3]<1.e-5 and E[0].max()<2.e-7
        R.append(dict(kind=kind,err=per.tolist(),ref_error=float(E[0].max()),det=float(d[0])))
    Path('runs/'+tag+'.json').write_text(json.dumps(dict(samples=len(x),seed=8217,forward=float(err.max()),pairs=R,
       anchor_geom=geom[0].tolist(),ct=w[0,1:].tolist(),O=F[0].tolist(),I=U[0].tolist()),indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
