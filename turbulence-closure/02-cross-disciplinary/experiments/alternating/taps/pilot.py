"""Optional continuation from fixed exploratory seeds to the discrete search.

This uses floating SLSQP. Only the final integer designs go into certify.py.
Changes to the optimizer or BLAS may alter this exploratory trajectory.
"""
from functools import lru_cache
from math import factorial
import json

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize

from design import SEEDS
from formulas import Taps

def constraints(s,p,w):
    j=np.arange(s,dtype=float)
    c=[]
    for l in range(p+1):
        c.append(np.r_[(-j)**l,l*(-j)**max(l-1,0)])
    for l in range(w):
        c.append(np.r_[np.zeros(s),(-1)**j*j**l])
    return np.array(c),np.r_[np.ones(p+1),np.zeros(w)]

def basis(s,p,w):
    c,r=constraints(s,p,w)
    c1=c/np.linalg.norm(c,axis=1)[:,None]
    v=np.linalg.lstsq(c1,r/np.linalg.norm(c,axis=1),rcond=None)[0]
    return v,null_space(c1)


def roots(a,b,nu):
    nu=np.asarray(nu)
    s=len(a)
    mat=np.zeros((len(nu),s,s),complex)
    mat[:,1:,:-1]=np.eye(s-1)
    mat[:,0,:]=a+nu[:,None]*1j*b
    return np.linalg.eigvals(mat)


def project(seed,s,w,p=4):
    v,T=basis(s,p,w)
    return T.T@(np.r_[seed[0],seed[1]]-v)


def optimize(s,w,lim,damp,seed,mi=90,
             lin_gain=.08,alt_gain=.03,min_damp=.005,cut=.58,p=4):
    # Stable roots at discrete frequencies + right direction near zero
    v,T=basis(s,p,w)
    rng=np.arange(s)
    j=rng
    ts=np.unique(np.r_[0.,np.arange(.12,.561,.04),np.linspace(.58,lim,13),cut])
    ts=ts[ts<=lim+1.e-8]
    band=(ts>0.)&(ts<=cut+1.e-8)
    de=np.exp(1j*ts[:,None])
    m=np.arange(-1,s)
    low=-np.abs(m[:,None]-j[None,:])**6/720.
    Ta,Tb=T[:s],T[s:]
    pr=np.arange(s-1,-1,-1)
    unit=Ta+1j*ts[:,None,None]*Tb
    qr=Tb.T@((-1)**j*j**w/factorial(w))
    gr=Ta.T@((-1)**j)
    gb=Tb.sum(axis=0)
    ic=np.cumsum(Ta,axis=0)[:-1]
    u0=project(seed,s,w,p)
    def eval0(u):
        a,b=np.split(v+T@u,2)
        z=roots(a,b,ts)
        phi=z[:,:,None]**pr
        dp=s*z**(s-1)-np.einsum('is,ijs->ij',(a[None]+1j*ts[:,None]*b[None])*pr,phi)/(z+1e-16)
        dz=np.einsum('ijs,isu->iju',phi, unit) / (dp[:,:,None]+1.e-14)
        absz=np.abs(z)
        dabsz=(np.conjugate(z)[:,:,None]*dz).real/(absz[:,:,None]+1.e-14)
        win=np.argmin(np.abs(z-de),axis=1)
        is_m=win[:,None]==rng
        g=np.r_[1.,-a]
        ralt=1+a@((-1)**j)
        alt=(b@((-1)**j*j**w/factorial(w)))/max(1e-3,ralt)
        dalt=(qr-gr*alt)/max(1e-3,ralt)
        gain=max(.001,b.sum())
        near=g@low@b/gain**2
        dnear=((-Ta.T@low[1:]@b+g@low@Tb)/gain**2-2*near*gb/gain)
        maxrad=np.where(is_m,1.-.0002*(ts[:,None]/lim)**6,1.-min_damp)
        maxrad[0]=damp
        sel=(ts[:,None]!=0.)|(~is_m)
        wt=np.where(is_m,1./np.maximum(ts[:,None],.15)**4,1.)
        val=np.r_[((maxrad-absz)*wt)[sel],(near-.0003),ralt-.012,b.sum()-.5]
        jac=np.vstack([(-dabsz*wt[:,:,None])[sel],dnear,gr,gb])
        # Average normalized error of the principal physical mode
        zz=z[band,win[band]]-de[band,0]
        dd=dz[band,win[band]]
        div=ts[band]**4
        rms=np.sqrt(np.mean(abs(zz/div)**2))
        drms=np.mean((dd*(np.conjugate(zz)/div**2)[:,None]).real,axis=0)/max(1.e-15,rms)
        c=np.cumsum(a)[:-1]-1.
        f=rms+lin_gain*(.005*(b@b+c@c)+.015/gain+.015/ralt)+alt_gain*np.sqrt(alt**2+.01)
        df=drms+lin_gain*(.01*(b@Tb+c@ic)-.015*gb/gain**2-.015*gr/ralt**2)+alt_gain*alt*dalt/np.sqrt(alt**2+.01)
        return f,df,val,jac
    @lru_cache(maxsize=2)
    def saved(u):
        return eval0(np.array(u))
    def val(u): return saved(tuple(u))
    result=minimize(lambda u:val(u)[:2],u0,method="SLSQP",jac=True,options=dict(
      ftol=2.e-10,maxiter=mi,disp=False),constraints=[dict(type="ineq",
      fun=lambda u:val(u)[2],jac=lambda u:val(u)[3])])
    u=result.x
    a,b=np.split(v+T@u,2)
    ok=val(u)[2].min()>-1.e-6
    return a,b,ok


def interval(Ta,Tb,margin,n=113):
    j=np.arange(Ta.shape[0])
    nvar=Ta.shape[1]
    alpha=.5*(1-np.cos(np.linspace(0.,np.pi,n)))
    grad=np.zeros((n,nvar))
    grad[:,-2]=-alpha
    grad[:,-1]=1.-alpha
    def detail(a,b,x,G):
        t=np.sqrt(1-x*x)
        h=x+1j*t
        dh=G*(1.-1j*x/t)[:,None]
        h0=h[:,None]**(-j)
        A=h-h0@a
        B=h0@b
        dA=dh*(1.+(h0@(j*a))/h)[:,None]-h0@Ta
        dB=h0@Tb-dh*((h0@(j*b))/h)[:,None]
        P=(A*B.conj()).real
        dP=(dA*B.conj()[:,None]+dB*A.conj()[:,None]).real
        N=abs(A)**2; D=margin**2*abs(B)**2
        dN=2.*(dA*A.conj()[:,None]).real
        dD=2.*margin**2*(dB*B.conj()[:,None]).real
        return P,dP,N,dN,D,dD

    def calc(a,b,r):
        x=-alpha*r[0]+(1-alpha)*r[1]
        p,dp,n,dn,d,dd=detail(a,b,x,grad)
        q,dq,m,dm,e,de=detail(a,b,-x,-grad)
        F=p*m-q*n
        K=p*e-q*d
        dF=dp*m[:,None]+p[:,None]*dm-dq*n[:,None]-q[:,None]*dn
        dK=dp*e[:,None]+p[:,None]*de-dq*d[:,None]-q[:,None]*dd
        base=np.maximum(F+K,.01)
        dbase=(dF+dK)*((F+K)>.01)[:,None]
        return (F-K)/base-1e-4, (dF-dK-(dbase*((F-K)/base)[:,None]))/base[:,None]
    return calc


def P(a,b):
    # Power basis in x=cos(theta)
    m=np.abs(np.arange(len(a))[:,None]-np.arange(len(b)))
    t=np.bincount(m.ravel(),weights=np.outer(a,b).ravel())
    return np.polynomial.chebyshev.cheb2poly(t)

def divide(c,w):
    g=np.polynomial.polynomial.polypow([-1.,1.],3)
    g=np.convolve(g,np.polynomial.polynomial.polypow([1.,1.],(w+1)//2))
    v,r=np.polynomial.polynomial.polydiv(c,g)
    assert np.max(abs(r)) < 1.e-6
    return v


def recurrence(s,w,lim,damp,seed,energy=.04,phase=.5,alias=.02,ot=.04,
        cut=.5,p=4,mi=120,one=.2,gain_max=0.,skew_margin=0.):
    # Parameters in the nullspace of the two moment constraints.
    v,T=basis(s,p,w)
    Ta,Tb=T[:s],T[s:]
    u=project(seed,s,w,p)
    a,b=np.split(v+T@u,2)
    poly=divide(P(np.r_[1.,-a],np.r_[0.,b]),w)
    pts=np.polynomial.polynomial.polyroots(poly)
    x=[r.real for r in pts if abs(r.imag)<1.e-7 and abs(r.real)<1.]
    assert len(x)==2
    start=np.r_[u,x]
    l=len(u)
    j=np.arange(s)
    # Coefficients of the real part of rho*conj(sigma), using low Chebyshev powers.
    freq=np.abs(np.arange(-1,s)[:,None]-j[None,:])
    ops=np.stack([np.polynomial.Chebyshev.basis(m,domain=[-1,1]).convert(kind=np.polynomial.Polynomial).coef.tolist()
                +[0.]*(s-m) for m in range(s+1)])[freq]
    for k in (1,1,1,*([-1]*((w+1)//2))):
        r=ops[:,:,:-1].copy()
        for u1 in range(1,r.shape[2]):
            r[:,:,u1]+=k*r[:,:,u1-1]
        ops=r
    # Frequency and history response.
    theta=np.linspace(.05,cut,21)
    T1=np.exp(-1j*theta[:,None]*j)
    theta2=np.linspace(.01,.36,18)
    T2=np.exp(-1j*(theta2[:,None]+np.pi)*j)
    vals=np.linspace(-1.,1.,121)[:,None]
    tests=np.linspace(.04,np.pi,113)
    V=np.exp(-1.j*tests[:,None]*j)
    dt=np.eye(l+2)
    Ta=np.c_[Ta,np.zeros((s,2))]
    Tb=np.c_[Tb,np.zeros((s,2))]
    Q=-np.cumsum(Ta,axis=0)[:-1]
    rho0=np.vstack((np.zeros(l+2),-Ta))

    aux=interval(Ta,Tb,skew_margin)
    def calc(z):
        a,b=np.split(v+T@z[:-2],2)
        r=z[-2:]
        rho=np.r_[1.,-a]
        q=np.cumsum(rho)[:-1]
        G=b.sum()
        dG=Tb.sum(axis=0)
        H=1+a@((-1)**j)
        dH=Ta.T@((-1)**j)
        # First parasitic root constraint, all zerofrequency poles.
        pz=np.roots(q)
        dpz=-(pz[:,None]**np.arange(s-2,-1,-1))@Q/np.polyval(np.polyder(q),pz)[:,None]
        dpz=(dpz*np.conjugate(pz)[:,None]).real
        check=damp*damp-abs(pz)**2
        dcheck=-2*dpz
        # Crossing quotient R(x) and derivative by synthetic division.
        qn=np.einsum('i,ijm,j->m',rho,ops,b)
        dqn=np.einsum('in,ijm,j->mn',rho0,ops,b)+np.einsum('i,ijm,jn->mn',rho,ops,Tb)
        eq=[]
        deq=[]
        for rr,dr in zip(r,dt[-2:]):
            for t in range(len(qn)-1,0,-1):
                dqn[t-1]+=dr*qn[t]+rr*dqn[t]
                qn[t-1]+=rr*qn[t]
            eq.append(qn[0]);deq.append(dqn[0])
            qn=qn[1:]
            dqn=dqn[1:]
        ev=vals**np.arange(len(qn))
        check=np.r_[check,ev@qn-.002]
        dcheck=np.vstack([dcheck,ev@dqn])
        # Distinct crossings at cos(theta)=r, norm constraints.
        sig=np.sqrt(1-r*r)
        h=r+1j*sig
        dh=dt[-2:]*(1-1j*r/sig)[:,None]
        R=h-h[:,None]**-j@a
        S=h[:,None]**-j@b
        dR=dh*(1+h[:,None]**(-j-1)@(j*a))[:,None]-h[:,None]**-j@Ta
        dS=h[:,None]**-j@Tb-dh*(h[:,None]**(-j-1)@(j*b))[:,None]
        check=np.r_[check,abs(R)**2-lim*lim*abs(S)**2,G-.7,H-.02]
        dcheck=np.vstack([dcheck,2*(dR*R.conj()[:,None]-lim*lim*dS*S.conj()[:,None]).real,dG,dH])
        if gain_max:
            C=V@q
            D=V@b
            check=np.r_[check,abs(C)**2-abs(D/gain_max)**2]
            dcheck=np.vstack((dcheck,2.*(C.conj()[:,None]*(V[:,1:]@Q)-D.conj()[:,None]*(V@Tb)/gain_max**2).real))
        if skew_margin:
            cg,dg=aux(a,b,r)
            check=np.r_[check,cg]
            dcheck=np.vstack([dcheck,dg])
        # Principal transfer error, a low-frequency phase constant,
        # Lyapunov history energy and near-Nyquist forced response.
        if min(G,H)<.0001:
            G=max(.001,G);H=max(.001,H)
        e=(1-a@(-j)**5-5*b@(-j)**4)/(120*G)
        de=(-Ta.T@(-j)**5-5*Tb.T@(-j)**4)/(120*G)-e*dG/G
        u=(-1)**j*j**w/factorial(w)
        alt=b@u/H
        dalt=Tb.T@u/H-alt*dH/H
        z1=np.exp(1j*theta)-T1@a
        z2=T1@b
        val=(z1/z2-1j*theta)/theta**4
        dval=-(T1@Ta+(T1@Tb)*(z1/z2)[:,None])/(z2*theta**4)[:,None]
        rms=np.sqrt(np.mean(abs(val)**2))
        drms=np.mean((dval*np.conj(val)[:,None]).real,axis=0)/max(1.e-10,rms)
        z1=-np.exp(1j*theta2)-T2@a
        z2=T2@b
        val=z2/z1
        dval=(T2@Tb+(T2@Ta)*val[:,None])/z1[:,None]
        peak=np.sqrt(np.mean(abs(val)**2))
        dpeak=np.mean((dval*np.conj(val)[:,None]).real,axis=0)/max(1.e-10,peak)
        M=np.diag(np.ones(s-2),1)
        M[:,0]=-q[1:]
        K=np.eye((s-1)**2)-np.kron(M,M)
        E=np.eye(s-1).ravel()
        W=np.linalg.solve(K,E).reshape(M.shape)
        L=np.linalg.solve(K.T,E).reshape(M.shape)
        trace=np.trace(W)
        dtrace=-2.*(L@M@W)[:,0]@Q
        gain=(q@q+b@b)
        dgain=2.*(b@Tb+q[1:]@Q)
        F=rms+phase*e*e+alias*peak+energy*np.log(1+abs(trace)/100)+ot*.05*gain+one*1.e-5*alt**2
        dF=drms+2.*phase*e*de+alias*dpeak+energy*dtrace*np.sign(trace)/(100+abs(trace))+ot*.05*dgain+2.*one*1.e-5*alt*dalt
        return F,dF,np.array(eq),np.array(deq),check,dcheck
    @lru_cache(maxsize=2)
    def vec(t):return calc(np.array(t))
    cons=[dict(type="ineq" if i==4 else "eq", fun=lambda z,i=i:vec(tuple(z))[i],
        jac=lambda z,i=i:vec(tuple(z))[i+1]) for i in (2,4)]
    bounds=[(None,None)]*l+[(-.9998,-.550),(-.35,.72)]
    res=minimize(lambda z:vec(tuple(z))[:2],start,jac=True,method='SLSQP',
                constraints=cons,bounds=bounds,options=dict(maxiter=mi,ftol=1.e-10))
    F,dF,eq,deq,c,dc=vec(tuple(res.x))
    a,b=np.split(v+T@res.x[:-2],2)
    ok=max(abs(eq))<1.e-6 and min(c)>-1.e-7
    return a,b,ok,(F,max(abs(eq)),min(c),res.nit,res.message)


def generate():
    # Rounded from exploratory searches on scalar stability and history gain.
    base={
        "double6": ([-.23164,1.46322,-.011172,-1.200625,.271731,.708486],
                    [2.021543,1.020243,-2.033824,.835865,1.746459,-.12193]),
        "triple7": ([-.792785,1.434083,1.117453,-1.048848,-.834643,.596459,.52828],
                    [1.827041,2.519632,-1.525045,-1.624394,2.067802,1.272687,-.201871]),
    }
    for key,lim,damp,alt in (("double6",.744,.953,.001),("triple7",.735,.963,.0008)):
        seed=base[key]
        s,w=SEEDS[key][:2]
        for step in (.685,.710,lim):
            a,b,ok=optimize(s,w,step,damp,seed,alt_gain=alt)
            if ok:
                seed=a,b
        yield key,seed
    # A rough nine-tap design, distinct from the final formula.
    old=Taps((233,509,-246,-250,147,128,56,46,-111),512,
             (8092,-649,-7385,6819,601,-294,1536,-2768,264),4096,2)
    seed=old.floats()[:2]
    for budget in (.32,.34):
        a,b,ok,result=recurrence(9,2,.732,.95,seed,energy=.32,phase=.85,
              alias=.07,ot=.03,cut=.50,mi=110,one=.22,gain_max=13.,skew_margin=budget)
        if not ok:
            raise ArithmeticError(("pilot did not reach the requested tolerances",result))
        seed=a,b
    yield "low9",seed


def check():
    out={}
    for key,(a,b) in generate():
        s,w,den,center=SEEDS[key][:4]
        estimated=np.rint(den*np.r_[a[1:],b[4+w:]]).astype(int)
        out[key]=dict(center=estimated.tolist(),recovered=bool(np.array_equal(center,estimated)))
    return out


if __name__=="__main__":
    print(json.dumps(check(),indent=2))
