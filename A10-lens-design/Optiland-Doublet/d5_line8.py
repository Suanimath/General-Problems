"""The remaining d-line astigmatism mode and all real wavelength
residuals on the affine rear line. No division by the gap momentum.
"""
from d5_affineback import *
def residual8(L,P,aff,goal,nom,f,A0,b0):
    n,m,h,u,v,S,Q,E,Pet=inputs(L,P).T
    c=polyline(L,P,aff,goal)
    a,d,V,Z,N,B,M,M2=[c[k]for k in ('A','D','V','Z','N','B','M','M2')]
    inv=1./(m*m*(m-1.)**2)
    chief=np.column_stack([P[:,2],v])
    xi=add(mul((m-1.)*v,V),mul(d,chief))
    dz=add(mul(chief,add(d,-mul(m*(1.+u),a))),-mul(v,V))
    beta=add(mul(m*m*u,V),-Z)
    aB=mul(a,B)
    En=mul(inv,add(
        mul(aB,xi,xi,add(mul(m*m*(1.+u),aB,M),mul(Z,beta))),
        mul(M,M2,dz,add(2.*mul(aB,xi),mul(V,dz)))))
    common=mul(c['den'],N)
    en=add(En,mul(E-np.broadcast_to(goal,(len(L),4))[:,2],common))
    pn=mul(c['p'],c['den'])
    sn=mul(c['s'],N);qn=mul(c['q'],N)
    W=np.zeros((len(L),8,11))
    W[:,0,:sn.shape[1]]=-sn/(2.*f*f)
    W[:,1,:qn.shape[1]]=-qn/(2.*f)
    W[:,2,:en.shape[1]]=-add(en,.5*pn)
    W[:,3,:en.shape[1]]=-en
    d0,d1,l0,l1=aff.T
    p0=1.+u-d0/(m-1.)
    coef0=b0+A0[:,:,:,0]*d0[:,None,None]+A0[:,:,:,2]*l0[:,None,None]
    coef1=A0[:,:,:,0]*d1[:,None,None]+A0[:,:,:,1]+A0[:,:,:,2]*l1[:,None,None]
    U=colors@coef0;J=colors@coef1
    H=mul(V,V,N)
    for k in range(4):
        t=k%2;j=k//2
        val=add(mul(a,U[:,t,j]),np.column_stack([np.zeros(len(L)),J[:,t,j]*p0]))
        m0=mul(val,H)
        W[:,4+k,:m0.shape[1]]=m0*(1. if j==0 else f)
    W*=coef[None,:,None]
    c.update(Et=en,energy=W,common=common)
    return c
def der(a):return a[:,1:]*np.arange(1,a.shape[1])
def critical(c,beta=1.,partial=False):
    w=c['energy'].copy()
    w[:,4:]*=beta
    v=c['V'];p=mul(c['A'],c['N'])
    Y=conv(w,w)
    # common=v^2 p, cancel one v from the stationarity equation.
    return add(mul(v,p,der(Y)),-2.*mul(Y,add(2.*mul(der(v),p),mul(v,der(p)))))
def pred(c,t):
    return np.column_stack([dotpoly(h,t)for h in c['energy'].transpose(1,0,2)])/dotpoly(c['common'],t)[:,None]
def goal8(goal,nom,f):
    s,q,e,p=goal
    return np.r_[-s/(2.*f*f),-q/(2.*f),-e-.5*p,-e,colors@nom[:,0],f*(colors@nom[:,1])]*coef
def test(tag='d5_line8',N='16000'):
    n=int(N);rng=np.random.default_rng(1497413)
    d=srcdata('d5_bestApex')
    f=d['f'];pool=pairs(1);ids=rng.choice(len(pool),int(N),False)
    I=pool[ids];L=G[I]
    P=front(d,L,ids,'pert244')
    goal,nom=targets(d,'match')
    A,b=columns(L,P,nom);aff=line(A,b)
    allg=rng.uniform(.0001,.5,len(L))
    with np.errstate(all='ignore'):
        yy=back(L,P,coords(L,P,aff,allg))
    good=np.isfinite(yy).all(1)&(np.max(abs(yy),axis=1)<24.)&(abs(yy[:,4])>.18)
    print('regular',sum(good),flush=True)
    I,L,P,aff,g,Y,A,b=[v[good]for v in [I,L,P,aff,allg,yy,A,b]]
    assert len(I)>3000
    c=residual8(L,P,aff,goal,nom,f,A,b)
    eq=critical(c)
    X=recover(Y,I,f)
    w=fd.forward(X,I)-goal8(goal,nom,f)
    val=pred(c,g)
    error=abs(w-val)/(1.+abs(w))
    err=np.max(error,axis=1)
    v=pred(c,g+1.e-20j)
    sl=np.sum(v*v,1).imag/1.e-20
    slope=dotpoly(eq,g)*dotpoly(c['V'],g)/dotpoly(c['common'],g)**3
    ds=abs(sl-slope)/(1.+abs(sl))
    qs=[.5,.9,.99,.999,1.]
    print('per component',error.max(0),np.quantile(err,qs),flush=True)
    print('gradient',np.quantile(ds,qs),eq.shape,flush=True)
    # Keep a diagnostic conditioning check, including a low-pole sample.
    j=np.argsort(ds)[-4:]
    print('worst',np.c_[j,g[j],sl[j],slope[j],ds[j],dotpoly(abs(c['common'][j]),g[j])/abs(dotpoly(c['common'][j],g[j]))],flush=True)
    assert np.quantile(err,.99)<1.e-7
    assert np.quantile(ds,.99)<1.e-6
    save=dict(N=n,seed=1497413,retained=len(I),component_quantiles=np.quantile(error,qs,axis=0).tolist(),
        max_component=np.quantile(err,qs).tolist(),derivative=np.quantile(ds,qs).tolist(),degree=eq.shape[1]-1)
    Path('runs/'+tag+'.json').write_text(json.dumps(save,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
