"""C18. Generate candidate real polynomials. This module is not a proof.
Inputs are the decimal five-coordinate prescriptions and ideal 412 constants.
Coordinates: a=2r-1, u=cos(azimuth), t=tan(field)/tan(20 degrees).
"""
import sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
if str(BASE) not in sys.path:sys.path.insert(0,str(BASE))
import numpy as np
from scipy.fft import dctn
from flint import arb as A,ctx
from common import read,save,Guard
from cubic_bound import must

FOLDER=BASE/'data/C18'
D=np.longdouble
TWO=D(2)

def case(name,wave):
    ctx.prec=224
    A0=A(0);A1=A(1)
    data=read(BASE/'data/C17/validation'/f'{name}.json')
    X=[str(v) for v in data['x']]
    c=[A(t) for t in X]
    # The reference encompasses both the rounded prescription used for C17
    # and the entire C03 real stationary-point box.
    if name=='reference':
        orig=read(BASE/'data/C03/cert/min00.json')['certificate']
        c=[v.union(A(x,orig['radius'])) for v,x in zip(c,orig['center'])]
    elif name!='protected':raise ValueError(name)
    gaps=list(map(A,[4,5,1,5,4]));gaps[2]=A(3)/2
    nd=[A('1.62041'),A('1.62005'),A('1.62041')]
    vd=[A('60.32'),A('36.43'),A('60.32')]
    mat=[A1,nd[0],A1,nd[1],A1,nd[2],A1]
    a,p=A1,A0
    for i in range(5):
        p-=a*c[i]*(mat[i+1]-mat[i])
        a+=p*gaps[i]/mat[i+1]
        if i==3:stop=(a-3*p)*50/9
    c.append((p+A1/50)/(a*(A1-nd[2])))
    gaps.append(a*50)
    w=[A1/A(z)**2 for z in ('486.1327','587.5618','656.2725')]
    d=(w[wave]-w[1])/(w[0]-w[2])
    u,v,z=[r+(r-1)*d/q for r,q in zip(nd,vd)]
    n=[A1,u,A1,v,A1,z,A1]
    beta=(A.pi()/9).tan()
    return dict(name=name,wave=wave,x=X,c=c,gaps=gaps,stop=stop,n=n,beta=beta)

def ld(x):
    if type(x)==list:return [ld(v) for v in x]
    return D(x.mid().str(40,radius=False))
def params(k):return tuple(ld(k[a]) for a in ('c','gaps','stop','n','beta'))

def cheb(n):return np.cos(np.arange(n+1,dtype=D)*(A_pi()/n))
def A_pi():
    ctx.prec=224
    return ld(A.pi())

def forward(rho,u,t,param,prefix=False):
    c,gaps,stop,n,beta=param
    Q=1-u*u
    X=rho;Y=-D('5.5')*t+u*rho
    W=1/np.sqrt(1+(beta*t)**2)
    U=0;V=beta*t*W
    out=[W]
    for i in range(4 if prefix else 6):
        R2=Q*X*X+Y*Y
        B=W-c[i]*(Q*X*U+Y*V)
        root=np.sqrt(B**2-c[i]**2*n[i]**2*R2)
        delta=n[i+1]**2-n[i]**2
        step=c[i]*R2/(B+root)
        h=X+step*U;y=Y+step*V;z=step*W
        mu=delta/(root+np.sqrt(root**2+delta))
        U=U-mu*c[i]*h;V=V-mu*c[i]*y;W=W+mu*(1-c[i]*z)
        out.extend((h,y,z,U,V,W,mu))
        if i==3:
            Astop=h+(2-z)*U/W
            Bstop=y+(2-z)*V/W
            if prefix:return Q*Astop**2+Bstop**2-stop**2
        X=h+(gaps[i]-z)*U/W
        Y=y+(gaps[i]-z)*V/W
    return out+[X,Y-50*beta*t,Astop,Bstop]

def boundary(u,t,param):
    p=np.full(np.broadcast(u,t).shape,D('5.6'),dtype=D)
    h=D('1.e-5')
    for _ in range(7):
        f=forward(p,u,t,param,True)
        df=(forward(p+h,u,t,param,True)-forward(p-h,u,t,param,True))/(2*h)
        p-=f/df
    must(np.isfinite(p).all(),'radius iteration')
    return p

def coeff(z):
    v=dctn(z,type=1,norm='forward')
    for i in range(z.ndim):
        sl=[slice(None)]*z.ndim;sl[i]=slice(1,-1)
        v[tuple(sl)]*=2
    return v

def generate(case_data,ns):
    nr,nu,nt=ns
    a=cheb(nr)[:,None,None]
    u=cheb(nu)[None,:,None]
    t=(cheb(nt)[None,None,:]+1)/2
    pp=params(case_data)
    C=boundary(u,t,pp)
    f=forward((a+1)/2*C,u,t,pp)
    z=np.zeros((len(f)+1,nr+1,nu+1,nt+1),dtype=D)
    z[0,0]=coeff(C[0])
    z[1,0,0]=coeff(f[0].ravel())
    for j in range(1,len(f)-2):
        z[j+1]=coeff(np.broadcast_to(f[j],z.shape[1:]))
    for j in (-1,-2):z[j,0]=coeff(f[j][0])
    return z

if __name__=='__main__':
    from time import perf_counter
    guard=Guard(FOLDER/'pilot')
    k=case('protected',0);t0=perf_counter()
    z=generate(k,(22,34,34))
    print('z',z.shape,'time',perf_counter()-t0)
    u=cheb(100)[None,:,None];t=cheb(100)[None,None,:]
    C=boundary(u,t,params(k))
    print('C range',C.min(),C.max())
    for i in range(3):
        norms=abs(z).sum(axis=tuple(j for j in (1,2,3) if j!=i+1)).max(axis=0)
        print(i,' '.join(f'{v:.1e}' for v in norms))
    guard.tick(1,1,True)
