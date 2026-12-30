"""Exact rational completion of the 8-mode small-aperture proxy.
For fixed shape and C, multiply by A = B + k z. ALL eight residuals
are quadratic polynomials in k. No division by z or by (m+z).
"""
from d5_sagfit import *
import d5_weld as weld
from d4_native import trace
def forward(x,i):
    # Independent reference using d5_action and full three-colour matrices.
    x=np.atleast_2d(x);i=np.atleast_2d(i)
    h=action.moments(x,i)[0]
    t=measures(x,G[i]);f=100.+x[:,8]
    return weld.scorevec(h,t[:,:,0],t[:,:,1]*f[:,None])
def projections(x,L):
    return weld.modes(7,14,1)@trace(x,L,10,7,14)[0]
def exact(x,L):
    x=np.atleast_2d(x);L=np.broadcast_to(L,(len(x),2,3))
    geo,M,C,T=data(x,L);f=x[:,8]+100.
    h=full(M,L[:,1,1],C,T)
    pix=measures(x,L)
    y=np.column_stack([-h[:,0]/(2*f*f),-h[:,1]/(2*f),-(h[:,2]+.5*h[:,3])*.5,-h[:,3]*.5,
       pix[:,:,0]@colors.T,(pix[:,:,1]-1.)@colors.T*f[:,None]])
    return y*coef
def refs(key,typ='match',alpha=1.):
    d=srcdata(key)
    assert d['stage']==1.
    g=exact(d['x'],d['L'])[0]
    r=projections(d['x'],d['L'])
    if typ=='zero':return 0.*g
    if typ=='match':return g
    if typ=='cal':return g-alpha*r
    if typ=='chrom':
        h=g.copy();h[4:]-=alpha*r[4:]
        return h
    if typ=='mono':
        h=g.copy();h[:4]-=alpha*r[:4]
        return h
    raise ValueError(typ)
def fullparam(L,geom,C,k):
    # Scale back from (C,k) even on z=-m where the T chart is singular.
    B,b,Z,v,*_=core0(L,geom)
    R,H,la,W=geom.T;n,m=L[:,:,1].T
    z=C*Z;A=B+z*k
    return np.column_stack([H/(n*C),W/C,k,z,A,R*C,C,la*C,-(1.+z)/(A*(m-1.)),C*k*(m+z)])
def profile(L,geom,C,f,goal):
    # w = (a0+a1*k+a2*k*k)/A in physical square-root score units.
    M=core0(L,geom);m=L[:,1,1];B,b,Z,v,S,Q,D,E=M
    x0,y0,r=coeff(M,m,C);z=Z*C
    q=C*(m+z);z2=z*z;d=b/C
    h=r*(m+z)-z**3/m**2;g=-1.-(1.+z)*(m+z)/(m*(m-1.))
    F,U,_,_=plane(L,geom)
    U[:,:,1]-=1.
    eps=colors@F;lat=colors@U
    t0=np.column_stack([-x0/(2*f*f),-y0/(2*C*f),-.5*C*(D+E),-C*E,
            eps[:,:,0]+eps[:,:,1]*C[:,None],(lat[:,:,0]+lat[:,:,1]*C[:,None])*(f/C)[:,None]])
    t1=np.column_stack([-Z*r*q/(2*f*f),-v*r*q/(2*C*f),-z2*v*v/m**2,-z2*v*v/m**2,
            eps[:,:,2]*q[:,None],lat[:,:,2]*(f*q/C)[:,None]])
    t0=t0*coef-goal
    t1=t1*coef
    a0=t0*B[:,None]
    a1=t0*z[:,None]+t1*B[:,None]
    a2=t1*z[:,None]
    e=h*d*d+2.*g*d+1.
    a0[:,2]-=coef[2]*(e+.5*(1.+z)/m);a0[:,3]-=coef[3]*e
    a1[:,2:4]-=coef[None,2:4]*(2.*(h*d+g)*v)[:,None]
    a2[:,2:4]-=coef[None,2:4]*(h*v*v)[:,None]
    return np.stack([a0,a1,a2],axis=2),B,z
def polyco(Y,B,z):
    d=conv(Y,Y)
    p=d[:,1:]*np.arange(1,5)*B[:,None]+d[:,:4]*(np.arange(4)-2)*z[:,None]
    return np.column_stack([p,2.*z*d[:,4]]),d
def objective(Y,B,z,k):
    h=Y[:,:,0]+k[:,None]*(Y[:,:,1]+k[:,None]*Y[:,:,2])
    return h/(B+k*z)[:,None]
def bounds(L,geom,C,f,B,z,low=.45,high=4.,kmax=9.,restrict=True):
    n,m=L[:,:,1].T;R,H,la,W=geom.T
    # Additional restrictions are for search only, not necessary for all legal designs.
    lower=2.00002/(m*f);upper=np.full_like(m,kmax)
    upper=np.minimum(upper,np.where(z>0.,(high-B)/np.maximum(z,1.e-40),
        np.where(z<0.,(low-B)/np.minimum(z,-1.e-40),np.where((B>=low)&(B<=high),kmax,-1.))))
    lower=np.maximum(lower,np.where(z>0.,(low-B)/np.maximum(z,1.e-40),
        np.where(z<0.,(high-B)/np.minimum(z,-1.e-40),0.)))
    if restrict:
        V=(L[:,:,1]-1.)/(L[:,:,0]-L[:,:,2])
        order=np.sign(V[:,1]-V[:,0])
        p=(m-1.)*la*C
        u=z+p*B
        # Rear power = (1+u-k*p)/A. Front power = -u.
        lower=np.maximum(lower,np.where(order*p<0.,(1.+u)*order/np.minimum(p*order,-1.e-40),-1.))
        upper=np.minimum(upper,np.where(order*p>0.,(1.+u)*order/np.maximum(p*order,1.e-40),
              np.where((p==0.)&((1.+u)*order<=0.),-1.,kmax)))
        upper=np.where((u*order>0.)&(H/C*f>=2.)&(W/C>=0.),upper,-1.)
    return lower,upper
def optk(L,geom,C,f,goal,low=.45,high=4.,kmax=9.,restrict=True):
    U,B,z=profile(L,geom,C,f,goal)
    pol,N=polyco(U,B,z)
    l,h=bounds(L,geom,C,f,B,z,low,high,kmax,restrict)
    good=np.flatnonzero(l<h)
    if not len(good):return good,np.array([]),np.array([]),np.array([]),np.array([])
    ix,j,k=proots(pol[good],0.,kmax)
    ix=good[ix]
    take=(k>l[ix])&(k<h[ix])
    key=np.r_[ix[take],good,good];ks=np.r_[k[take],l[good],h[good]]
    typ=np.r_[np.zeros(sum(take),int),np.ones(len(good),int),np.full(len(good),2)]
    val=np.sum(objective(U[key],B[key],z[key],ks)**2,axis=1)
    order=np.lexsort((val,key))
    keep=order[np.r_[True,np.diff(key[order])!=0]]
    return key[keep],ks[keep],val[keep],typ[keep],np.bincount(ix[take],minlength=len(L))[key[keep]]
def verify(tag='d5_dfull',count='15000'):
    import scipy.optimize as so
    rng=np.random.default_rng(7191)
    d=srcdata('d5_bestApex');f=d['f'];N=int(count);P=pairs(1);idx=rng.choice(len(P),N,replace=False);I=P[idx];L=G[I]
    g=geometry(d,L,'jump493',idx);C=rng.uniform(.5,13.,N)
    k=rng.uniform(.02,1.,N)
    # Include the z=0, -m, -m^2 and -1 cases.
    n,m=L[:,:,1].T;R,H,la,W=g.T
    B,_,Z,v,*_=core0(L,g)
    u=C*(Z+(m-1.)*la*B)
    for j,forced in enumerate([0.*m,-m,-m*m,-np.ones_like(m)]):
        sub=np.arange(j,N,17);g[sub,2]=(u[sub]-forced[sub])/(B[sub]*(m[sub]-1.)*C[sub])
    goal=refs('d5_bestApex','cal')
    P,B,z=profile(L,g,C,f,goal)
    v=objective(P,B,z,k)
    y=fullparam(L,g,C,k)
    x=recover(y,I,f)
    check=forward(x,I)-goal
    err=np.max(abs(check-v)/(1.+abs(check)),0)
    p,d0=polyco(P,B,z)
    der=pve(p,k)/(B+z*k)**3
    gg=np.sum(objective(P,B,z,k+1.e-22j)**2,1).imag/1.e-22
    dif=abs(der-gg)/(1.+abs(gg))
    print('physical terms',err,'gradient',np.quantile(dif,[.5,.95,1]),flush=True)
    ww=np.argsort(dif)[-5:]
    print('worst',np.column_stack((ww,C[ww],k[ww],z[ww],(B+k*z)[ww],der[ww],gg[ww],dif[ww])),flush=True)
    print('conditioning',pve(abs(p[ww]),k[ww])/(abs(pve(p[ww],k[ww]))+1.e-30),flush=True)
    from d5_dheight import comparison,stationary
    dh,gh,vh,use=comparison(L,g,C,k,f,goal)
    d0k=abs(dh-gh)/(1.+abs(gh))
    ek=np.max(abs(check-vh)/(1.+abs(check)),0)
    cond=abs(dh-gg)/(1.+abs(gg))
    print('two bases',sum(use),d0k.max(),ek.max(),cond.max(),flush=True)
    assert max(np.max(err),np.max(ek))<1.e-7 and max(d0k.max(),cond.max())<1.e-6
    l,h=bounds(L,g,C,f,B,z)
    ord,ks,minv,code,num=stationary(L,g,C,f,goal)
    tests=[]
    for j in np.unique(np.r_[np.arange(0,len(ord),max(1,len(ord)//60)),np.where(num>1)[0][:48],np.argmin(minv)]):
        a=ord[j]
        def ev(q):
            y=(P[a,:,0]+q[...,None]*(P[a,:,1]+q[...,None]*P[a,:,2]))/(B[a]+z[a]*q)[...,None]
            return (y*y).sum(-1)
        grid=np.linspace(l[a],h[a],1001);v=ev(grid)
        cand=[v[0],v[-1]]
        for t in np.where((v[1:-1]<=v[:-2])&(v[1:-1]<=v[2:]))[0]+1:
            r=so.minimize_scalar(lambda u:ev(np.asarray(u)),method='bounded',bounds=(grid[t-1],grid[t+1]),options=dict(xatol=1.e-13))
            cand.append(r.fun)
        delta=(min(cand)-minv[j])/(1.+minv[j])
        assert delta>=-1.e-8,(a,delta)
        tests.append([int(a),int(num[j]),float(delta)])
    report=dict(n=N,seed=7191,goal=goal.tolist(),physical_error=err.tolist(),legacy_rate_error=float(dif.max()),physical_2=ek.tolist(),rate_error=float(d0k.max()),vs_alt=float(cond.max()),active=np.bincount(code).tolist(),
      roots=np.bincount(num).tolist(),selected=len(ord),comparisons=tests,lowest=min(x[2]for x in tests))
    print('selected',len(ord),report['active'],report['roots'],report['lowest'],flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(report,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
