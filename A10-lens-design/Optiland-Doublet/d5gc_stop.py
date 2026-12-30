"""Paraxial pupil aiming inside a two-element objective. For a prescribed
axial and lateral response at a real wavelength, invert the regular chart
with a quartic at a free gap stop, degree <=5 or <=6 at its endpoints,
and a pair of quadratics at the final optical surface.
"""
from d5gc_orders import *
from d5_sagcoma import proots
def vec(*v):
    if len(v)<3:v=(*v,*([0.*v[0]]*(3-len(v))))
    return np.column_stack(v)
def prod(A,B):
    return A[:,:,None]*B[:,None,:]
def mul(A,B):
    return conv(A,B)[:,:3]
def shift(B):
    return np.column_stack([np.zeros(len(B)),B[:,:2]])
def stop_polys(K,L,depth,slot,wave,az,lat,tau):
    """Target is height and field response at the d Gaussian focal plane.
    h_ref is assumed positive for pupil orientation. Negative h_ref charts
    would need a common sign reversal in the aperture coefficient.
    """
    p,q,b,u,a,v,e,k=K;n,m=L[:,:,1].T;N,M=L[:,:,wave].T
    fac=lambda z:lens_factors(K,n,m,N,M,z)
    P,R,T,H=[vec(*h)for h in fac(depth)[:4]]
    E=vec(e,-b);U=vec(k,-u)
    C=vec(1.+0.*p);X=shift(C)
    co=lambda q:q[:,None,None]if np.ndim(q)else q
    if slot in (10,0):
        F=prod(H,R)-prod(P,T)-co(az)*prod(E,U)
        _,_,_,_,t,B=fac(depth)
        D=prod(vec(*t),R)+prod(vec(B),T)-co(lat)*prod(C,U)
    elif slot==1:
        # h_d=a+px. h_wave is the first-lens upper-left element.
        j=n/N*(N-1.)/(n-1.)
        HD=vec(a,p);H1=vec(1+j*(a-1.),j*p)
        F=prod(mul(HD,E),R)-co(lat)*prod(mul(HD,P),U)-co(az)*prod(E,U)
        D=prod(C,T)+prod(X,R)-co(lat)*prod(H1,U)
    elif slot==2:
        # Stop exactly on the front face of the second element.
        HD=vec(a,-p)
        F=co(lat)*(prod(H,U)-prod(P,shift(U)))-prod(E,T-shift(R))
        D=prod(E,mul(HD,R))-co(lat)*prod(P,mul(HD,U))-co(az)*prod(E,U)
    elif slot==4:
        # Free air stop at distance x+tau after lens one, y-tau before lens two.
        hd=a-p*tau
        F=co(lat)*prod(H-tau[:,None]*P,U)-prod(E,T-tau[:,None]*R)
        D=co(hd)*(prod(E,R)-co(lat)*prod(P,U))-co(az)*prod(E,U)
    elif slot in (3,11):
        # det(M)=1 gives a lateral response depth / A_wave.
        R0,T0=[vec(*h)for h in fac(np.zeros_like(depth))[1:3]]
        F=prod(H,R0)-prod(P,T0)-co(depth/lat)*prod(E,U)
        D=prod(H,R)-prod(P,T)-co(az/lat)*prod(E,U)
    else:raise KeyError(slot)
    return F,D
def coordinates(K,x,y,L,depth,slot,wave,tau):
    """Independent direct pre-/post-stop transmission matrices."""
    a,b,c,d,t,g,k=geo(K,x,y,*L[:,:,1].T)
    def oriented(j):
        N,M=L[:,:,j].T
        P,_,first,last=raymap(a,b,c,d,t,g,k,N,M)
        Z,U=focus(P,depth)
        if slot in (10,0):return Z,U,x*0+1.,x*0
        if slot==1:h,w=first[:2]
        if slot in (4,2):
            l=g if slot==2 else x+tau
            h,w=first[0]+l*first[2],first[1]+l*first[3]
        if slot in (3,11):h,w=P[:2]
        return Z,U,h,w
    _,_,h0,j0=oriented(1)
    Z,U,h,w=oriented(wave)
    return h0*Z/h,U-Z*w/h,h0,h
def value(F,x,y):
    a,b,c=[dot(F[:,j],y)for j in range(3)]
    d,e,f=[F[:,j,1]+2.*y*F[:,j,2]for j in range(3)]
    return a+x*(b+c*x),b+2.*c*x,d+x*(e+x*f)
def solve_pair(F,G,slot,span=6.):
    # Normalize each equation prior to Sylvester elimination.
    F=F/np.max(abs(F),axis=(1,2))[:,None,None];G=G/np.max(abs(G),axis=(1,2))[:,None,None]
    a,b,c=F.transpose(1,0,2);d,e,f=G.transpose(1,0,2)
    if slot in (11,3):
        V=conv(a,f)-conv(c,d)
        P=conv(V,V)-conv(conv(a,e)-conv(b,d),conv(b,f)-conv(c,e))
    else:
        assert np.max(abs(f),initial=0.)<1.e-14
        P=conv(a,conv(e,e))-conv(b,conv(d,e))+conv(c,conv(d,d))
    i,j,y=proots(P,-span,span,False)
    if slot in (3,11):
        u,v=quadratic(dot(d[i],y),dot(e[i],y),dot(f[i],y))
        x=np.r_[u,v];j=np.r_[j,j+8];i=np.r_[i,i];y=np.r_[y,y]
    else:
        x=-dot(d[i],y)/dot(e[i],y)
    sel=np.flatnonzero((abs(x)<12.)&np.isfinite(x))
    i=i[sel];j=j[sel];x=x[sel];y=y[sel]
    A=F[i];B=G[i]
    for k in range(3):
        u,a,b=value(A,x,y);v,c,d=value(B,x,y)
        det=a*d-b*c;dx=(u*d-v*b)/det;dy=(v*a-u*c)/det
        ok=(abs(dx)<.03*(1.+abs(x)))&(abs(dy)<.03*(1.+abs(y)))
        x-=np.where(ok,dx,0.);y-=np.where(ok,dy,0.)
    u,a,b=value(A,x,y);v,c,d=value(B,x,y)
    angle=abs(a*d-b*c)/(np.hypot(a,b)*np.hypot(c,d))
    keep=np.flatnonzero(np.isfinite(angle)&(np.maximum(abs(u),abs(v))<1.e-7))
    return tuple(v[keep]for v in (i,j,x,y,angle))
def verify(tag='d5gc_stop'):
    rng=np.random.default_rng(31785);stats=[]
    for order in [0,1]:
        t=context(order);size=400;K0=catalogue(t,size,78231,'regular');K=pivot(*K0)
        x=-rng.uniform(.04,.45,size);y=rng.uniform(.34,.86,size);tau=.3*(x+y)-x
        depth=K0[2];L=np.broadcast_to(t['L'],(size,2,3))
        for slot in SLOTS:
            for j in [0,2]:
                az,lat,h0,h=coordinates(K,x,y,L,depth,slot,j,tau)
                F,Q=stop_polys(K,L,depth,slot,j,az,lat,tau)
                err=[]
                for M in (F,Q):
                    residue=value(M,x,y)[0]
                    err.append(float(np.max(abs(residue)/(1.+np.max(abs(M),axis=(1,2))))))
                assert max(err)<1.e-8
                with np.errstate(all='ignore'):
                    i,z,r,s,ang=solve_pair(F,Q,slot)
                ids=np.unique(i[abs(x[i]-r)+abs(y[i]-s)<1.e-5])
                assert len(ids)>size*.94
                stats.append(dict(order=order,slot=slot,wave=j,n=size,hit=len(ids),error=err))
                print('check',order,slot,j,len(ids),max(err),flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(stats,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
