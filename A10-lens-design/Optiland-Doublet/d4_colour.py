"""Expanding and contracting thick achromats in marginal-height coordinates.
A and C (hence EFL) are imposed before material screening. Primary colour
is quadratic in gap momentum. Exact two-line colour is a rational function.
"""
from d4_opt import *
def unpack(x,g):
    n,m=g[...,0,1],g[...,1,1]
    t,b,d=10.*x[...,3],10.*x[...,4],10.*x[...,5]
    f=x[...,8]+100.
    p=(n-1.)*x[...,0]*.01
    h=1.-p*t/n
    u=(n-1.)*x[...,1]*.01*h-p
    y=h+u*b
    v=u-(m-1.)*x[...,2]*.01*y
    A=y+v*d/m
    return h,u,A,t,b,d,f
def focus(h,u,A,t,b,d,f,g):
    n,m=g[...,0,1],g[...,1,1]
    k0=n*(1.-h)/t; k1=-(u+k0)/h
    y=h+b*u;v=m*(A-y)/d
    k2=(u-v)/y;k3=(v+1./f)/A
    c=[k0/(n-1.),k1/(1.-n),k2/(m-1.),k3/(1.-m)]
    return c,v
def fixed(h,u,A,t,b,d,f,g):
    c,_=focus(h,u,A,t,b,d,f,g)
    return np.stack(np.broadcast_arrays(100*c[0],100*c[1],100*c[2],.1*t,.1*b,.1*d,0.,.5,f-100.),-1)
def matrix(c,t,b,d,n,m):
    x=1.-t/n*(n-1.)*c[0]
    p=(n-1.)*(x*c[1]-c[0])
    y=x+b*p
    q=p-(m-1.)*y*c[2]
    A=y+d*q/m
    C=q+(m-1.)*A*c[3]
    return A,C
def exposure(h,u,A,t,b,d,f,g):
    v,w=(g[...,1]-1.)/(g[...,0]-g[...,2]) if g.ndim==2 else np.moveaxis((g[...,1]-1.)/(g[...,0]-g[...,2]),-1,0)
    y=h+b*u
    E=(1.-h)**2/t-h*u
    J=(A-y)**2/d+y*u+A/f
    return E/v+J/w


def quadratic(h,A,t,b,d,f,g):
    V=(g[...,1]-1.)/(g[...,0]-g[...,2])
    w=V[...,1]/V[...,0]
    a=b*(1.+b/d)
    q=h*(1.-w)-2.*b*(A-h)/d
    r=(A-h)**2/d+A/f+w*(1.-h)**2/t
    return a,q,r
def roots(h,A,t,b,d,f,g):
    a,q,r=quadratic(h,A,t,b,d,f,g)
    D=q*q-4.*a*r
    large=(-q-np.copysign(np.sqrt(D.clip(min=0)),q))*.5
    # Small root remains correctly scaled as gap tends to zero.
    return r/large,large/a,D
def pair(h,u,A,t,b,d,f,g):
    cv,v=focus(h,u,A,t,b,d,f,g)
    F,p=matrix(cv,t,b,d,g[...,0,0],g[...,1,0])
    C,q=matrix(cv,t,b,d,g[...,0,2],g[...,1,2])
    return C/q-F/p,F-C,p-q
def tune(h,u,A,t,b,d,f,g,count=3,aim=0.):
    for k in range(count):
        a=pair(h,u,A,t,b,d,f,g)[0]
        grad=pair(h,u+1.e-21j,A,t,b,d,f,g)[0].imag*1.e21
        x=np.clip((a-aim)/grad,-.005,.005)
        u=u-x
    return u
def verify_math(tag='d4math'):
    rolls=[]
    for key in ['r3limit','d4plane0','d4exp0']:
        x,j,_=load(key)
        z=G[j];h,u,A,t,b,d,f=unpack(x,z)
        p,r,D=roots(h,A,t,b,d,f,z)
        cv,v=focus(h,u,A,t,b,d,f,z)
        fd=pair(h,u,A,t,b,d,f,z)
        linear=exposure(h,u,A,t,b,d,f,z)
        F=z[:,1]+1.e-19j*(z[:,0]-z[:,2])
        Y,K=matrix(cv,t,b,d,*F)
        slope=(-Y/K).imag*1.e19
        assert abs(slope+f*f*linear)<1.e-10
        assert abs(fixed(h,u,A,t,b,d,f,z)[:6]-x[:6]).max()<1.e-10
        out=[]
        for root in [p,r]:
            y=tune(h,root,A,t,b,d,f,z,5)
            real=pair(h,y,A,t,b,d,f,z)

            out.append(dict(primary=root,after=y,axial=real[0],lateral=real[1],dC=real[2]))
        rolls.append(dict(key=key,x=h,u=u,A=A,analytic=-f*f*linear,complex=slope,exact=fd,roots=out,D=D))
        print(key,u,A,-f*f*linear,fd,out[0],flush=True)
    rng=np.random.default_rng(2408)
    n=15000
    h=rng.uniform(.5,1.6,n);A=rng.uniform(.65,2.2,n)
    t=rng.uniform(3.,160.,n);d=rng.uniform(3.,100.,n)
    b=rng.uniform(.01,28.,n);f=rng.uniform(99.1,100.9,n)
    L=G[rng.choice(unique,(n,2))]
    p,r,D=roots(h,A,t,b,d,f,L)
    u=rng.uniform(-.04,.04,n)
    cv,v=focus(h,u,A,t,b,d,f,L)
    F=L[...,1]+1.e-21j*(L[...,0]-L[...,2])
    W,K=matrix(cv,t,b,d,F[:,0],F[:,1])
    obs=(-W/K).imag*1.e21
    pred=-f*f*exposure(h,u,A,t,b,d,f,L)
    err=np.max(abs(obs-pred)/(1.+abs(obs)))
    valid=(D>0)&(abs(p)<.2)&(abs(h+b*p)>.1)
    z=exposure(h,p,A,t,b,d,f,L)
    err2=abs(z[valid]).max()
    print('random',n,err,valid.sum(),err2,flush=True)
    assert err<2.e-9 and err2<1.e-12
    P.joinpath(tag+'.json').write_text(json.dumps(dict(anchors=rolls,n=n,valid=int(valid.sum()),
        check=err,error_root=err2),indent=1)+'\n')

