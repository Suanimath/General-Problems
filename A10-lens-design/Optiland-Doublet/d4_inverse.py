"""Exact two-line focal *and* power response for a two-element objective.

Let T be the rear thickness and Q=T*c3, g the gap. The marginal ray
immediately before element two has height b and momentum u. For each
wavelength the affine forms A=b+(T*u-Q*(m-1)*b)/m and U=T*u-Q*(m-1)*b
satisfy C=U/T+(m-1)*c4*A. Prescribed A_F-A_C gives one line in (T,Q).
Eliminating T*c4 between C_d=-1/f and C_F-C_C gives one conic.
Their intersection gives both candidate branches without dividing by
an F-C difference of nearly equal quantities. Non-regular systems require
separate analysis. These are seed charts, not feasibility certificates.
"""
from d4_generator import *
def ends(z,G):
    h,u,A,t,b,d,f=unpack(z,G)
    c,v=focus(h,u,A,t,b,d,f,G)
    W,K=matrix([y[...,None]for y in c],t[...,None],b[...,None],d[...,None],G[...,0,:],G[...,1,:])
    return W[...,0]-W[...,2],K[...,0]-K[...,2]
def diff(x):
    return x[...,0]-x[...,2]
def rays(z,glass):
    n,m=glass[...,0,:],glass[...,1,:]
    v=-(n-1.)*z[...,0,None]*.01
    a=1.+z[...,3,None]*10.*v/n
    u=v+(n-1.)*z[...,1,None]*.01*a
    b=a+z[...,4,None]*10.*u
    return u,b,m
def rear(z,g,da=0.,dc=0.,scale=50.):
    """Vectorized two-root map. A_target and C_target differences are signed F minus C."""
    u,b,m=rays(z,g)
    f=z[...,8]+100.
    V=u/m;Y=(m-1.)*b
    H=Y/m
    dP=scale*diff(V);dQ=-diff(H)
    off=da-diff(b)
    norm=np.hypot(dP,dQ)
    tP,tQ=dP/norm,dQ/norm
    T0=scale*tP*off/norm;Q0=tQ*off/norm
    Tv=-scale*tQ;Qv=tP
    def mats(x,y,h):
        U=u*x[...,None]-Y*y[...,None]
        A=b*h+U/m
        D=(m-1.)*A
        return diff(U)-x*dc,D[...,1],U[...,1]+x/f,diff(D)

    a,b0,c,d=mats(T0,Q0,1.)
    aa,bb,cc,dd=mats(Tv,Qv,0.)
    c0=a*b0-c*d
    c1=a*bb+aa*b0-c*dd-cc*d
    c2=aa*bb-cc*dd
    disc=c1*c1-4.*c2*c0
    large=-.5*(c1+np.copysign(np.sqrt(np.maximum(disc,0.)),c1))
    with np.errstate(divide='ignore',invalid='ignore'):
        s0=np.where(large==0.,-c1/(2.*c2),c0/large)
        s1=large/c2
        out=[]
        for s in (s0,s1):
            T=T0+s*Tv;Q=Q0+s*Qv
            x=z.copy();x[...,5]=T*.1;x[...,2]=100.*Q/T
            A=b[...,1]+T*V[...,1]-Q*H[...,1]
            good=(disc>=0.)&(norm>1.e-13)&(T>1.e-5)&np.isfinite(T)&(abs(A)>1.e-7)&np.isfinite(x[...,2])
            out.append((x,A,good))
    return out,disc
def test(tag='d4exact',seed=51793):
    digest=[];examples=[]
    rng=np.random.default_rng(int(seed));n=18000
    Z=np.zeros((n,9));g=G[rng.choice(unique,size=(n,2))]
    Z[:,:3]=rng.uniform(-4.8,4.8,(n,3))
    Z[:,3:6]=rng.uniform([.2,.003,.2],[17.,4.,13.],(n,3))
    Z[:,8]=rng.uniform(-.999,.999,n)
    # Geometries include irregular glass orders, large wedge angles and A<0.
    for k in ('r3limit','d4plane0','d4exp0','d4exp1'):
        if not Path('models/'+k+'.json').exists():continue
        z,I,_=load(k);L=G[I]
        u,v=ends(z,L)
        observations=[]
        for dx,dy in ((u,v),(0.,0.)):
            R,D=rear(z,L,dx,dy)
            for y,a,ok in R:
                fields=None
                if ok:fields=list(ends(y,L))
                observations.append(dict(t=y[5]*10.,c=y[2]*.01,A=a,valid=bool(ok),rec=fields,target=[dx,dy]))
        examples.append(dict(key=k,branches=observations))
        print(k,[(round(o['t'],4),round(o['A'],5))for o in observations],flush=True)

    dA,dC=ends(Z,g)
    A=unpack(Z,g)[2]
    R,disc=rear(Z,g,dA,dC)
    err=[]
    for x,a,ok in R:
        t,t2=ends(x[ok],g[ok])
        relative=np.maximum(abs(t-dA[ok])/(1.+abs(dA[ok])),abs(t2-dC[ok])/(1.+abs(dC[ok])))
        e=np.maximum(abs(x[:,5]-Z[:,5]),abs(x[:,2]-Z[:,2]))/(1.+abs(Z[:,5]))
        err.append(np.where(ok,e,np.inf))
        digest.append(dict(valid=int(ok.sum()),max_target=float(relative.max())))
    best=np.minimum(*err)
    good=(abs(A)>.1)&(Z[:,5]>.2)
    rec=best[good]
    print('roundtrip',len(rec),sum(rec<1.e-8),np.quantile(rec,[.5,.99,1.]),digest,flush=True)
    assert sum(rec>1.e-7)<n*.0005
    record=dict(rng=int(seed),test_count=n,regular=int(good.sum()),matched=int(sum(rec<1.e-8)),error_quantiles=np.quantile(rec,[.5,.95,.99,1.]).tolist(),
                targets=digest,examples=examples)
    P.joinpath(tag+'.json').write_text(json.dumps(record,indent=1)+'\n')

