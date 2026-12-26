"""Direct reference in an unpacked (N+2) half-spectrum with a 3N product grid."""
import numpy as np
from lattice import Memory,AXIS,NU,DT,grid,mask,pack,layers,resize,FIT
from law import MULTISTEP,load
from transfer import jacobian


def rhs(w,n,p):
    """Compute a high-padded ordinary Jacobian and project onto all active modes."""
    return jacobian(resize(w,2*n),n+2)*mask(n,p.subset,n+2)


def physical(src,x,p,steps,folder=FIT):
    if x.ndim!=2 or x.shape[1]!=len(x)//2+1:
        raise ValueError("initial half-spectrum")
    n=len(x);k=n//2
    xi,yi=np.broadcast_arrays(*grid(n+2)[:2])
    xi,yi=np.rint(xi),np.rint(yi)
    q=xi**2+yi**2
    iq=1./np.maximum(q,1.)
    mult=1.+(xi>0)
    support=mask(n,p.subset,n+2)
    visible=mask(n,"bare",n+2)
    a=np.maximum(xi,np.abs(yi)).astype(int)
    g,extra,center,slope=layers(src,n,p,folder)[:,np.minimum(a,k)]
    if p.angular:
        extra+=slope*(a**2*iq-center)
    if p.method=="jh":
        stats=load(src,n)
        extra=(2./p.A)**1.5*stats.jh_lambda*q*(q-stats.jh_gamma)
    extra=np.maximum(p.rate*extra,-.05)
    h=DT[src]/p.k
    clock=(1.+(q*(h/p.cap)**2)**8)**(-1./16.) if p.cap else np.ones_like(q)
    damp=clock*(.1+NU[src]*q+extra)
    gamma=clock*g
    v=np.zeros_like(q)
    if AXIS[src]:
        v[4,0]=v[-4,0]=-2.
    else:
        v[0,4]=-2.
    v*=clock
    bound=clock*(.1+NU[src]*q) if p.method=="jh" else damp
    lam=bound[support].min()
    fade=np.exp(-h*lam)
    force=-np.sqrt((v*v*mult/gamma).sum())*np.expm1(-h*lam)/lam
    G=np.exp(-(np.pi*2/n)**2*q/6.)
    D=np.exp(-h*damp)
    T=np.exp(-.5*h*damp)
    vstar=v/damp
    y=resize(x,n+2)/G*visible

    def measure(w,factor):
        a=abs(w)**2*mult*factor
        return np.sqrt([(a*iq).sum(),a.sum()])

    def f(y):
        v=gamma*rhs(y,n,p)
        if p.method=="jh":
            w=mult*abs(y)**2
            rho=.95*(q*w).sum()/w.sum() if w.sum() else 0.
            h0=(2./p.A)**1.5*np.sqrt((q*q*w).sum())/(k**6*(1.-.95/np.log(k)))
            v+=clock*(extra+h0*q*(rho-q))*y
        return v

    out=[y.copy()]
    history=[]
    count=0
    initial=measure(y,G**2*visible)
    A,B=MULTISTEP[p.scheme]
    for i in range(steps):
        k1=f(y)
        if i<3:
            k2=f(T*(y-vstar+.5*h*k1)+vstar)
            k3=f(T*(y-vstar)+vstar+.5*h*k2)
            k4=f(D*(y-vstar)+vstar+h*T*k3)
            target=vstar+D*(y-vstar)+h/6.*(D*k1+2.*T*(k2+k3)+k4)
        else:
            items=[(y,k1),*history]
            target=vstar+sum(D**(j+1)*(A[j]*(a-vstar)+h*B[j]*b)
                             for j,(a,b) in enumerate(items))
        history=[(y,k1),*history[:2]]
        if not np.isfinite(target).all() or np.max(abs(target*G*visible))>1.e4:
            raise ArithmeticError(("peak",i+1))
        limit=fade*measure(y,1./gamma)+force*np.array([.25,1.])
        norm=measure(target,1./gamma)
        correction=min(1.,*np.divide(limit,norm,out=np.ones_like(norm),where=norm>0.))
        count+=int(correction<1.)
        y=target*correction if p.guard else target
        if (i+1)%p.k==0 and np.any(measure(y,G**2*visible)>10.*initial):
            raise ArithmeticError(("energy",i+1))
        out.append(y.copy())
    return np.stack(out),count


def pack_reference(y,n,p):
    z=pack(n,p.subset)
    return z.gather(resize(y,z.pad))
