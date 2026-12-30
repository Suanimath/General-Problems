"""Univariate residual vector at fixed dimensionless shape+v.
The expansion is a Laurent polynomial in C of powers -2 to 3. The
necessary aperture and material tests are kept separate from the guide.
"""
from d5_strips import *
def first3(L,geom):
    N,M=L[:,:,1].T;r,h,l,w=np.broadcast_to(geom,(len(L),4)).T
    x=np.ones_like(r);e=np.zeros_like(r)
    a,b,u,v=x,e,e,x;S=Q=E=P=e
    for n,m,c,t in [(x,N,r,h),(N,x,x,w),(x,M,l,e)]:
        i=u+n*c*a;j=v+n*c*b
        q=c*(m-n)
        y=u-q*a;z=v-q*b
        W=a*(u/n**2-y/m**2)
        S=S+W*i*i;Q=Q+W*i*j;E=E+W*j*j;P=P+q/(n*m)
        a=a+t*y/m;b=b+t*z/m;u=y;v=z
    return a,b,u,v,S,Q,E,P
def powers(L,geom,v,f,goal,nom):
    B,b,Z,V,S,Q,E,P=first3(L,geom)
    m=L[:,1,1];w=m-1.;A=B+v*Z;d=b+v*V
    o=np.ones_like(m);nil=np.zeros_like(m)
    HB=np.column_stack([m*m,Z])/(m*m*w*w)[:,None]
    an=np.column_stack([m,Z])
    X=np.column_stack([-m*d,w*A*V-m*Z*d])  # C*(m-1)*I_42*A
    SM=mul(A,HB,an,an);SM[:,3]+=S
    QM=-mul(HB,an,X);QM[:,3]+=Q
    EM=mul(1./A,HB,X,X);EM[:,3]+=E
    PM=np.column_stack([nil,nil,1./(m*A),P+Z/(m*A)])
    spec,lat,_,_=plane(L,geom)
    ff=np.broadcast_to(f,(len(m),));F=ff[:,None]
    a=np.broadcast_to(nom,(len(L),3,2))
    G=np.broadcast_to(goal,(len(L),4))
    SM[:,0]-=G[:,0];QM[:,1]-=G[:,1];EM[:,2]-=G[:,2];PM[:,2]-=G[:,3]
    R=np.zeros((len(m),8,6))
    R[:,0,2:]=-SM/(2.*F*F)
    R[:,1,1:5]=-QM/(2.*F)
    R[:,2,:4]=-EM-.5*PM;R[:,3,:4]=-EM
    # C*k*(m+z) = v*(m+CZ)
    for j,coef0 in enumerate((spec,lat)):
        a0=coef0[:,:,0]+coef0[:,:,2]*(v*m)[:,None]
        a1=coef0[:,:,1]+coef0[:,:,2]*(v*Z)[:,None]
        if j==0:
            R[:,4:6,2]=(a0-a[:,:,j])@colors.T
            R[:,4:6,3]=a1@colors.T
        else:
            R[:,6:,1]=(a0@colors.T)*F
            R[:,6:,2]=((a1-a[:,:,j])@colors.T)*F
    return R*coef[None,:,None]
def station(R):
    p=conv(R,R)
    return p*(np.arange(p.shape[1])-4.)
def verify(tag='d5_scaleFull',num='16000'):
    X,I=archived(int(num));L=G[I];f=X[:,8]+100.;C=f*X[:,1]/100.;v=X[:,5]*10.*C/(f*L[:,1,1])
    R=normalized(X);valid=(abs(C)>.049)&(abs(C)<20.)&np.all(np.isfinite(R),axis=1)&(np.max(abs(R),1)<100.)
    X,I,L,f,C,v,R=[p[valid]for p in [X,I,L,f,C,v,R]]
    goal,nom=targets(srcdata('d5_bestApex'),'match')
    T=fd.forward(X,I)-np.vstack([goal8(goal,nom,a)for a in f])
    matrix=powers(L,R,v,f,goal,nom)
    obs=eval6(matrix,C,-2)
    err=np.max(abs(obs-T)/(1.+abs(T)),axis=1)
    choose=[.5,.99,.999,1.]
    d=station(matrix)
    # Compare against independent full rear profile, including its change
    # of reduced thickness k=v/C when C varies.
    alt=C.astype(complex)*(1.+1.e-21j)
    q=cv6(L,R,alt,v)
    terms=amplitudes6(q,L,f,goal,nom)
    ref=np.sum(terms*terms,1).imag/1.e-21
    out=dotpoly(d,C)/C**4
    de=abs(out-ref)/(1.+abs(ref))
    good=np.min(abs(q.real),axis=1)>1.e-4
    print('terms',len(T),np.quantile(err,choose),err[0],flush=True)
    print('deriv',sum(good),np.quantile(de[good],choose),de[0],flush=True)
    assert np.quantile(err,.99)<1.e-7 and err[0]<1.e-9 and np.quantile(de[good],.99)<1.e-6
    info=dict(num=len(X),power_range=[-2,3],stationary_degree=d.shape[1]-1,derivative_samples=int(sum(good)),
      forward=np.quantile(err,choose).tolist(),derivative=np.quantile(de[good],choose).tolist(),anchor=[float(err[0]),float(de[0])])
    Path('runs/'+tag+'.json').write_text(json.dumps(info,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
