"""Physical two-variable search at fixed first lens and rear d momentum.
q=b/B, j=k/B. Then beta=1/B=v-u*q and gamma=g/B=h*q-t.
The common denominator on all eight response components is beta*(1+z*j).
All physical length bounds in this study are explicit, not contest rules.
"""
from d5_backscan import *
def to_projective(L,P,z,g,k):
    n,m,h,u,v,*_=inputs(L,P).T
    B=h+u*g
    return (P[:,2]+v*g)/B,k/B
def from_projective(L,P,z,q,j):
    n,m,h,u,v,*_=inputs(L,P).T
    beta=v-u*q;gamma=h*q-P[:,2]
    B=1./beta;g=gamma*B;k=j*B;A=(1.+z*j)*B
    return np.column_stack([P[:,2],g,k,z,A,P[:,0],P[:,1],(u-z)*beta/(m-1.),-(1.+z)/((m-1.)*A),B])
def setup(L,P,z,goal,nom,f):
    n,m,h,u,v,S,Q,E,Pet=inputs(L,P).T
    s,q,e,p=np.broadcast_to(goal,(len(L),4)).T
    inv=1./(m*m*(m-1.)**2)
    D=(m*m*u-z)*inv;H=(m*m+z)*inv
    A,y=columns(L,P,nom)
    B=colors@y
    V=np.einsum('dj,rjcl->rdcl',colors,A)
    b=np.concatenate([B[...,None],V],axis=-1)
    b[:,:,1,:]*=np.broadcast_to(f,(len(m),))[:,None,None]
    spectra=b.transpose(0,2,1,3).reshape(-1,4,4)
    data=np.column_stack([m,h,u,v,S-s,Q-q,E-e,Pet-p,D,H,P[:,2],z,np.broadcast_to(f,(len(m),))])
    return data,spectra
def numerator(core,q,j):
    data,spectra=core
    m,h,u,v,S,Q,E,Pet,D,H,t,z,f=data.T
    U=m*u-z;b=m+z;L=u-z;w=m-1.
    beta=v-u*q;gamma=h*q-t;a=1.+z*j;den=beta*a
    V=w*v+L*q
    X=(w-b*j)*(v-L*q)-m*(1.+z)*q
    s=S*den+a*(D*U*U+H*b*b*a)
    c=Q*den+a*(D*U*V-H*b*X)
    e=E*den+D*V*V*a+H*X*X
    p=Pet*den+beta**2*(L*a+1.+z)/m
    delta=L*b*j
    T=np.column_stack([beta,beta*delta,gamma*(1.+u-delta/w),b*j+gamma*delta/w])
    Y=np.einsum('rij,rj->ri',spectra,T)*np.array(a).reshape(-1,1)
    return np.column_stack([-s/(2.*f*f),-c/(2.*f),-e-.5*p,-e,Y])*coef,den
def amplitudes(core,q,j):
    a,d=numerator(core,q,j)
    return a/d[:,None]
def coefficients(core):
    n=len(core[0]);p=np.empty((n,3,3,8))
    ones=np.ones(n)
    for i in range(3):
        for k in range(3):
            p[:,i,k]=numerator(core,ones*(i-1),ones*(k-1))[0]
    # Samples at -1,0,1 give the constant, linear and quadratic terms.
    C=np.array([[0.,1.,0.],[-.5,0.,.5],[.5,-1.,.5]])
    return np.einsum('ai,bj,rijc->rabc',C,C,p,optimize=True)
def constraints(core,sign=1.,gmin=0.,gmax=8.,kmin=None,kmax=9.,amin=.4,amax=4.,bmin=.025,bmax=16.,order=1.):
    # Rows c0+c1*q+c2*j >=0. |B| cap and all upper bounds are proposal
    # limits. A>0. s=sign(B) may be -1. Isolated rear power uses sign(A).
    m,h,u,v,S,Q,E,Pet,D,H,t,z,f=core[0].T
    if kmin is None:kmin=2./(m*f)
    zero=np.zeros_like(z);one=np.ones_like(z)
    def row(a,b,c):return np.column_stack([a+zero,b+zero,c+zero])
    beta=row(v,-u,0.);gamma=row(-t,h,0.);a=row(1.,0.,z)
    j=row(0.,0.,1.);o=row(1.,0.,0.)
    s=np.broadcast_to(sign,u.shape)[:,None]
    return np.stack([s*beta-o/bmax,o/bmin-s*beta,s*(gamma-gmin*beta),s*(gmax*beta-gamma),
        s*(j-np.broadcast_to(kmin,u.shape)[:,None]*beta),s*(kmax*beta-j),
        s*(a-amin*beta),s*(amax*beta-a),
        np.broadcast_to(order,u.shape)[:,None]*row(1.+u,0.,z-u)],axis=1)
def evaluate_coeff(p,q,j):
    y=np.column_stack([q*0+1.,q,q*q]);w=np.column_stack([j*0+1.,j,j*j])
    return np.einsum('ri,rj,rijc->rc',y,w,p,optimize=True)
def validate(tag='d5_projective',num='16000'):
    x,I=archived(int(num));L=G[I];f=x[:,8]+100.
    P=lens1(x,L);z=rays(x,I)[:,3]
    g=x[:,4]*10./f;k=x[:,5]*10./(f*L[:,1,1])
    q,j=to_projective(L,P,z,g,k)
    Y=from_projective(L,P,z,q,j)
    sol=recover(Y,I,f)
    d=srcdata('d5_bestApex');goal,nom=targets(d,'match')
    core=setup(L,P,z,goal,nom,f)
    order=np.sign(V[I[:,1]]-V[I[:,0]]);sign=np.sign(Y[:,9])
    raw=constraints(core,sign,order=order)
    slack=raw@np.column_stack([1.+0.*q,q,j])[:,:,None]
    A=Y[:,4];B=Y[:,9];m=L[:,1,1];c3,c4=Y[:,7:9].T
    physical=np.column_stack([1./abs(B)-1./16.,1./.025-1./abs(B),
        g/abs(B),(8.-g)/abs(B),(k-2./(m*f))/abs(B),(9.-k)/abs(B),
        (A-.4)/abs(B),(4.-A)/abs(B),order*(m-1.)*A*(c3-c4+k*(m-1.)*c3*c4)])
    act=fd.forward(x,I)-np.vstack([goal8(goal,nom,a)for a in f])
    n0,den=numerator(core,q,j)
    v=amplitudes(core,q,j)
    p=coefficients(core)
    test=evaluate_coeff(p,q,j)
    rng=np.random.default_rng(91759)
    qr=q+rng.uniform(-.4,.4,len(q));jr=j+rng.uniform(-.4,.4,len(q));nt=numerator(core,qr,jr)[0]
    rep=dict(seed=91759,total=len(x),negative=int(sum(sign<0.)),grid={})
    for label,reference,observed in [('back',x[:,:6],sol[:,:6]),('slack',physical,slack[:,:,0]),('modes',act,v),
            ('nominal',n0,test),('new',nt,evaluate_coeff(p,qr,jr))]:
        err=np.max(abs(reference-observed)/(1.+abs(reference)),axis=1)
        vals=np.quantile(err,[.5,.99,.999,1.])
        print(label,vals,err[0],flush=True)
        rep['grid'][label]=dict(quantiles=vals.tolist(),anchor=float(err[0]))
        assert vals[1]<1.e-7 and err[0]<1.e-8
    Path('runs/'+tag+'.json').write_text(json.dumps(rep,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
