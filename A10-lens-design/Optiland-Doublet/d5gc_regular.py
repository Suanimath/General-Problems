"""A globally regular d-line chart. The only inverse in the matrix
parameterization is (p^2+q^2)^(-1). This handles b=0, u=0 and vanishing
isolated powers without patching any physical wavelength or thickness.
The sensor row inverse is still quintic.
"""
from d5gc_bph import *
from fractions import Fraction

def pivot(p,q,A,D):
    h=p*p+q*q
    b=p*D+q;u=q*A+p
    return p,q,b,u,q/h,p/h,(p-q*D)/h,(q-p*A)/h
def geo(K,x,y,n,m):
    p,q,b,u,a,v,e,k=K
    a=a+p*x;v=v+q*y;e=e-b*x;k=k-u*y
    return (1-a)/((n-1)*e),(b-1)/((n-1)*e),(1-u)/((m-1)*k),(v-1)/((m-1)*k),n*e,x+y,m*k
def lens_factors(K,n,m,N,M,Z):
    p,q,b,u,a,v,e,k=K
    s=n/N;r=s*(N-1)/(n-1)
    t=m/M;w=t*(M-1)/(m-1)
    A=1+r*(a-1);B=1+r*(b-1)
    U=1+w*(u-1);V=1+w*(v-1)
    P=(1-A*B)/s;P1=-r*p*B/s
    Q=(1-U*V)/t;Q1=-w*q*U/t
    R=k*U-Z*Q;R1=-u*U-Z*Q1
    S=t*k*k+Z*k*V;S1=R-2*t*u*k+Z*(k*w*q-u*V);S2=R1+t*u*u-Z*w*q*u
    H=e*A;H1=e*r*p-b*A-P;H2=-b*r*p-P1
    T=s*e;T1=B-s*b
    return (P,P1),(R,R1),(S,S1,S2),(H,H1,H2),(T,T1),B
def coeffs(K,n,m,N,M,Z):
    (P,P1),(R,R1),(S,S1,S2),(H,H1,H2),(T,T1),B=lens_factors(K,n,m,N,M,Z)
    return ((R*H-S*P, R1*H-S1*P,-S2*P),
            (R*H1-S*P1, R1*H1-S1*P1,-S2*P1),
            (R*H2,R1*H2),
            (R*T+S*B,R1*T+S1*B,S2*B),
            (R*T1,R1*T1))
def equations(K,L,Z,w,d,wy=None):
    p,q,b,u,a,v,e,k=K;n,m=L[:,:,1].T
    W=[coeffs(K,n,m,L[:,0,j],L[:,1,j],Z)for j in range(3)]
    if wy is None:wy=w
    out=[]
    for col in range(5):
        ww=w if col<3 else wy
        out.append(sum(np.column_stack(obj[col])*s for obj,s in zip(W,ww)if s!=0.))
    f,g,h,l,r=out
    f[:,0]-=d[0]*e*k;f[:,1]+=d[0]*e*u
    g[:,0]+=d[0]*b*k;g[:,1]-=d[0]*b*u
    l[:,0]-=d[1]*k;l[:,1]+=d[1]*u
    return out
def quadratic(A,B,C):
    # A+B*x+C*x*x. Two branch candidates; a linear equation is allowed.
    z=-.5*(B+np.copysign(np.sqrt(np.maximum(0.,B*B-4*A*C)),B))
    return np.where(C!=0.,z/C,-A/B),A/z
def dual(P):
    # Second Sylvester elimination in y. Both rows are quadratic in y.
    A,B,C,D,E=P
    a,b=[np.column_stack([U[:,k]for U in (A,B,C)])for k in range(2)]
    c=np.column_stack([A[:,2],B[:,2]])
    d,e=[np.column_stack([D[:,k],E[:,k]])for k in range(2)]
    f=D[:,2:3]
    g=a*f-conv(c,d)
    h=conv(a,e)-conv(b,d)
    k=b*f-conv(c,e)
    z=-conv(h,k)
    z[:,:5]+=conv(g,g)
    return z
def pair_values(P,x,y):
    A,B,C,D,E=P
    a,b,c,d,e=[dot(v,y)for v in P]
    u=a+x*(b+x*c);v=d+e*x
    ux=b+2.*x*c;uy=A[:,1]+2.*A[:,2]*y+x*(B[:,1]+2.*B[:,2]*y+x*C[:,1])
    vx=e;vy=D[:,1]+2.*D[:,2]*y+x*E[:,1]
    return u,v,ux,uy,vx,vy
def recover(P,side='direct',span=8.):
    from d5_sagcoma import proots
    if side=='direct':
        r,j,y=proots(resultant(P),-span,span,False)
        a,b,c,d,e=[dot(q[r],y)for q in P]
        norm=abs(P[4][r,0])+abs(P[4][r,1]*y)
        ratio=abs(e)/np.maximum(1.e-18,norm)
        v=np.flatnonzero((ratio<1.e-4)|(abs(e)<1.e-11))
        extra=quadratic(a[v],b[v],c[v])
        x=np.concatenate([-d/e,*extra]);r=np.r_[r,r[v],r[v]];y=np.r_[y,y[v],y[v]]
        j=np.r_[j,j[v]+5,j[v]+10]
    else:
        r,j,x=proots(dual(P),-span,span,False)
        D,E=P[3],P[4]
        y0,y1=quadratic(D[r,0]+E[r,0]*x,D[r,1]+E[r,1]*x,D[r,2])
        r=np.r_[r,r];j=np.r_[j+15,j+20];x=np.r_[x,x];y=np.r_[y0,y1]
    # Residual refinement only on the algebraic model. Geometric and
    # spectral verification below is independent of elimination residuals.
    keep=np.flatnonzero(np.isfinite(x+y)&(abs(x)<20.*span)&(abs(y)<20.*span))
    x=x[keep];y=y[keep];r=r[keep];j=j[keep]
    A=[v[r]for v in P]
    for l in range(3):
        f,g,fx,fy,gx,gy=pair_values(A,x,y)
        det=fx*gy-gx*fy
        dx=(gy*f-fy*g)/det;dy=(fx*g-gx*f)/det
        step=(abs(dx)<.03*(1.+abs(x)))&(abs(dy)<.03*(1.+abs(y)))
        x=x-np.where(step,dx,0.);y=y-np.where(step,dy,0.)
    f,g,fx,fy,gx,gy=pair_values(A,x,y)
    norm=np.hypot(fx,fy)*np.hypot(gx,gy)
    trans=abs(fx*gy-fy*gx)/norm
    return r,j,x,y,trans

def exact(tag='d5gc_regular'):
    H=Fraction
    stats=dict(cases=0,zero_u=0,zero_b=0,zero_p=0,zero_q=0,positive=0)
    for pp,qq in [(-4,6),(5,-2),(0,2),(2,0),(1,4),(-4,1),(3,5),(-3,-1)]:
        p,q=H(pp,3),H(qq,3)
        for A in ([H(4,5),H(9,4),-p/q]if q else [H(9,5)]):
            for D in ([H(-4,5),H(5,13),-q/p]if p else [H(2)]):
                K=pivot(p,q,A,D);b,u=K[2:4]
                for x0,y0 in [(2,3),(-3,2),(1,-1),(5,7),(17,-5),(-11,15)]:
                    x,y=H(x0,7),H(y0,9)
                    n,m=H(5,3),H(3,2)
                    if (K[6]-b*x)*(K[7]-u*y)==0:continue
                    cv=geo(K,x,y,n,m);M,_,first,last=raymap(*cv,n,m)
                    assert M==(A,1-A*D,-1,D) and first[2]==-p and last[2]==-q
                    for N,T in [(n,m),(n+H(1,69),m+H(1,85)),(n-H(1,120),m-H(1,220))]:
                        Z=H(17,19)
                        S=raymap(*cv,N,T)[0]
                        poly=coeffs(K,n,m,N,T,Z)
                        a0,b0,c0,d0,e0=[sum(j*y**i for i,j in enumerate(row)) for row in poly]
                        U,V=focus(S,Z);e=K[6]-b*x;k=K[7]-u*y
                        assert U*e*k==a0+x*(b0+c0*x) and V*k==d0+x*e0
                    for name,v in [('zero_b',b),('zero_u',u),('zero_p',p),('zero_q',q)]:
                        stats[name]+=int(v==0)
                    stats['cases']+=1;stats['positive']+=int(min(cv[4:])>0)
    print('exact pivot and spectral checks',stats,flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(stats,indent=1)+'\n')
def verify(tag='d5gc_recovery'):
    rng=np.random.default_rng(97473);report=[]
    for k in (KEY,'r2reverse'):
        t=target_rec(k);A,B,C,D=t['M'];p,q,b,u,g0=t['frame'];z=t['Z']
        size=1024
        r,s=p*(1.+.15*rng.normal(size=size)),q*(1.+.15*rng.normal(size=size))
        a=A+.15*rng.normal(size=size);d=D+.15*rng.normal(size=size)
        a[:96]=-r[:96]/s[:96]
        d[96:192]=-s[96:192]/r[96:192]
        K=pivot(r,s,a,d)
        x=-.16+.2*rng.normal(size=size);y=.35+.25*rng.normal(size=size)
        L=np.broadcast_to(t['L'],(size,2,3));n,m=L[:,:,1].T
        cv=geo(K,x,y,n,m)
        w=np.array([1.,0.,-1.])
        rows=[np.array(focus(raymap(*cv,L[:,0,c],L[:,1,c])[0],z))for c in range(3)]
        goal=rows[0]-rows[2]
        pol=equations(K,L,z,w,goal)
        hit=[];stats=dict(key=k,total=size)
        for side in ('direct','reverse'):
            with np.errstate(all='ignore'):i,j,u0,v0,c=recover(pol,side)
            take=np.flatnonzero((abs(u0-x[i])+abs(v0-y[i]))<1.e-6)
            found=np.unique(i[take]);hit.append(found)
            stats[side]=[len(found),int((found<96).sum()),int(((found>=96)&(found<192)).sum())]
        stats['union']=len(np.union1d(*hit))
        assert stats['union']>1000
        print('dual recovery',stats,flush=True)
        report.append(stats)
    Path('runs/'+tag+'.json').write_text(json.dumps(report,indent=2)+'\n')
def test():
    if not Path('runs/d5gc_regular.json').exists():exact()
    if not Path('runs/d5gc_recovery.json').exists():verify()
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
