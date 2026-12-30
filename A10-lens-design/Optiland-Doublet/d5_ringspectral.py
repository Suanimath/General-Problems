"""F,d,C chief and axial constraints in the reciprocal front chart.
The bivariate coefficients are indexed by ascending sigma then z.
"""
from d5_sigma import *
def data2(x,u,n,m,goal):
    S,Q,_,_=np.broadcast_to(goal,(len(x),4)).T
    c1=-x/(n-1.);w=-x/n**2
    a=(n*u-x)/(n-1.);alpha=x/n**2-u
    chi0=Q-w*c1-alpha*a;chi1=w*c1*c1-S
    (A,B,diff,Ta,T,v,W,J,Y),values=polyfr(x,u,n,m,goal)
    U0,U1,r0,r1,*_=values
    z=np.column_stack([np.zeros(len(x)),np.ones(len(x))])
    q0=add(U0,-mul(m,Ta),-mul(z,chi0))
    q1=add(U1,-mul(z,chi1))
    # U-u*gap = W + z*U,  (eta*s) (u-z)-W=u*gap.
    hb=np.column_stack([m**3,m+m*m,np.ones(len(m))])/(m*m*(m-1.)**2)[:,None]
    k0=add(T,mul((m-1.)*(1.+u),hb))
    return (U0,U1,W,v,q0,q1,z,hb,T,k0)
def stable_y(x,u,n,m,goal,z,w):
    # Stable at arbitrarily small u, and at both x = 0 and z = 0.
    d=data2(x,u,n,m,goal)
    U0,U1,W,v,q0,q1,_,hb,T,k0=d
    eta=1.-x*w
    U=U0+U1*w
    omega=dotpoly(v,z)*w
    W=dotpoly(W,z)+omega
    gap=(dotpoly(q0,z)+w*dotpoly(q1,z))/(W*eta)
    D=dotpoly(k0,z)+v[:,1]*w
    H=dotpoly(hb,z)
    t=U*D/(eta*W*H*(m+z))
    B=U*(u-z)/(eta*W)
    A=B+z*t
    c3=eta*W/((m-1.)*U)
    return np.column_stack([w/eta,gap,t,z,A,-x/(n-1.),(u-x)*eta/(n-1.),c3,-(1.+z)/(A*(m-1.)),B])
def spcoef(x,u,L,goal,nom,wave='fc',axis=0,data=None):
    n,m=L[:,:,1].T
    if data is None:data=data2(x,u,n,m,goal)
    U0,U1,W,v,q0,q1,z,hb,T,k0=data
    target=np.broadcast_to(nom,(len(L),3,2))[:,:,axis]
    # eta W H b. d-line alignment makes a d-line monomial vanish.
    wh=mul(hb,W);vh=mul(hb,v)
    den=np.stack([wh,add(vh,-mul(x,wh)),add(mul(-x,vh),np.zeros_like(wh))],axis=1)
    coeff=np.zeros((len(x),4,5))
    if isinstance(wave,str):weights=FC_WEIGHTS[wave]
    else:weights=wave
    for j,wt in enumerate(weights):
        if not wt:continue
        if j==1:
            coeff[:,:3]+=wt*den*(axis-target[:,j])[:,None,None];continue
        N,M=L[:,0,j],L[:,1,j]
        a=(N-1.)/(n-1.)
        r=(M-1.)/(m-1.);c=(m-M)/((m-1.)*M)
        d=1.-a
        if axis==0:
            h0=np.ones(len(x));h1=x*(N-n)/(N*(n-1.))
            p0=u*a;p1=(u-x)*a*h1
        else:
            h0=np.zeros(len(x));h1=n/N
            p0=np.ones(len(x));p1=(u-x)*a*h1
        I=[add(mul(W,h0),mul(q0,p0)),add(mul(W,h1),mul(v,h0),mul(q0,p1),mul(q1,p0)),
             add(mul(v,h1),mul(q1,p1))]
        J=[U0*p0,U1*p0+U0*p1,U1*p1]
        E=[p0-u*h0-target[:,j],p1-u*h1+x*target[:,j]]
        D=add(mul(1.+u,hb),-mul(r,T))
        # W grows by z*r1*sigma, T and k0 only by r1*sigma.
        Z=-r*v[:,1]
        for a1 in range(3):
            coeff[:,a1]+=wt*add(mul(c,add(mul(D,I[a1]),mul(k0,J[a1]))),np.zeros_like(wh))
            coeff[:,a1+1]+=wt*add(mul(c,add(mul(Z,I[a1]),mul(v[:,1],J[a1]))),np.zeros_like(wh))
        for a1 in range(2):
            coeff[:,a1]+=wt*mul(wh,E[a1])
            coeff[:,a1+1]+=wt*add(mul(vh,E[a1]),np.zeros_like(wh))
    return [coeff[:,j]for j in range(4)],[den[:,j]for j in range(3)]
def bezout(F,G):
    def m(j,k):return add(mul(F[j],G[k]),-mul(F[k],G[j]))
    a,b,c,d,e,f=m(1,0),m(2,0),m(3,0),add(m(3,0),m(2,1)),m(3,1),m(3,2)
    rows=[mul(a,d,f),2*mul(b,c,e),-mul(a,e,e),-mul(d,c,c),-mul(f,b,b)]
    return add(*rows),add(*(abs(q)for q in rows))
def evaluate2(F,w,z):
    h=dotpoly(F[-1],z)
    for q in F[-2::-1]:h=h*w+dotpoly(q,z)
    return h
def verify(tag='d5_ringSpectra',num='16000'):
    X,I=archived(int(num));goal=mono(X,I);L=G[I];n,m=L[:,:,1].T
    x,u,e,z=rays(X,I).T
    t=lens1(X,L)[:,2]*e
    f=100.+X[:,8]
    ref=spectral_matrices(X,L)[1]
    y=stable_y(x,u,n,m,goal,z,t);v=recover(y,I,f)
    origerr=np.max(abs(v[:,:6]-X[:,:6])/(1.+abs(X[:,:6])),axis=1)
    quant=[.5,.99,.999,1.]
    print('stable gap',np.quantile(origerr,quant),flush=True)
    near=abs(u)<1.e-4
    out=dict(total=len(X),fixed=np.quantile(origerr,quant).tolist(),near_gap=int(sum(near)),
      near_error=np.quantile(origerr[near],quant).tolist(),probes=[])
    sample0=np.random.default_rng(378145).uniform(-.001,.001,ref.shape)
    prepared=data2(x,u,n,m,goal)
    for wave in ('fc','blue','red','sec'):
        H=[]
        for axis in (0,1):
            poly0,D=spcoef(x,u,L,goal,sample0,wave,axis,prepared)
            raw=evaluate2(poly0,t,z)/evaluate2(D,t,z)
            true=(ref-sample0)[:,:,axis]@np.array(FC_WEIGHTS[wave])
            err=abs(raw-true)/(1.+abs(true))
            print(wave,axis,np.quantile(err,quant),err[0],flush=True)
            assert np.quantile(err,.99)<1.e-7 and err[0]<1.e-9
            a,_=spcoef(x,u,L,goal,ref,wave,axis,prepared)
            H.append(a)
            out['probes'].append(dict(kind=wave,component=axis,errors=np.quantile(err,quant).tolist()))
        if wave=='fc':
            p,sc=bezout(*H)
            err=abs(dotpoly(p,z))/(1.e-80+dotpoly(abs(p),abs(z)))
            print('bezout',np.quantile(err,quant),'extrema',p.shape,flush=True)
            out.update(bezout=np.quantile(err,quant).tolist())
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
