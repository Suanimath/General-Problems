"""CPU check. Full-grid checker masks and ordinary multistep histories only."""
import numpy as np
from design import N,G,support,grid
from direct import canonical,quadratic,resize,fixture
from law import DT,scalar
from ring_fit.ring_profile import align


class Failed(ArithmeticError):
    def __init__(self,step,reason):
        self.step=step
        super().__init__(reason)


def extension(w,p):
    """Return the unknown layer in the desired frame and its phase on the visible field."""
    if p.method!="line":
        return np.zeros((G,G//2+1),complex),1.
    _,z,phase=canonical(w,"line")
    if p.aligned:
        return z,phase
    angles,_=align(w)
    x,y=grid(G)[:2]
    return z*np.exp(1j*(x*angles[0]+y*angles[1])),1.


def stress(w,p,c,z,phase):
    """Compute a single-color bracket. For the checker use all G² grid points."""
    m=G if p.rule=="checker" else p.width
    x,y,_,iq=grid(m)[:4]
    active=support(p,np.rint(x),np.rint(y))
    pad=resize(w*np.conj(phase),m)+resize(z,m)
    shift=1.
    if p.rule.startswith("oct"):
        shift=np.exp((1-2*c)*.5j*np.pi*(x+y)/m)
    a=1j*iq*active*pad*shift
    vx,vy=np.fft.irfft2([x*a,y*a],norm="forward")
    t=np.stack([vx**2-vy**2,vx*vy])
    if p.rule=="checker":
        sy,sx=np.indices((m,m))
        t*=2*((sx+sy)%2==c)
    u,v=np.fft.rfft2(t,norm="forward")
    return resize((x*y*u+(y**2-x**2)*v)*active*np.conj(shift),N)*phase


def exact(w,p,z,phase):
    """Independent Jacobian via four derivative fields on an oversized grid."""
    x,y=grid(N)[:2]
    mask=support(p,x,y)
    a=w*np.conj(phase)*mask
    b=z*support(p,*grid(G)[:2])
    return quadratic(a,b,2*N)*mask*phase


def reference(p,x,steps):
    """Only finite runs. Reconstruct integrating factor histories in direct form."""
    if p.start>p.k or x.shape!=(N,N//2+1):
        raise ValueError("input")
    u,v,q,iq,_,filt=grid(N)
    h=DT["kf"]/p.k
    op=scalar("kf",N,p)
    ext=op.force/op.decay
    mult=1.+(u>0)
    E=np.exp(-op.decay*h)
    r=np.sqrt(E)
    a,b=p.coefficients
    z=phase=None
    def pair(w,t,start=False):
        nonlocal z,phase
        if start or t%p.every==0:
            z,phase=extension(w,p)
        c=t%2 if p.mode=="alternate" else 0
        now=stress(w,p,c,z,phase)
        if p.mode=="average" or start and p.mode=="alternate":
            both=.5*(now+stress(w,p,1-c,z,phase))
        else:
            both=now
        add=0.
        if p.method=="jh":
            power=abs(w)**2*mult
            m=power.sum()
            mu=.95*(q*power).sum()/m if m else 0.
            lam=(2./p.A)**1.5*np.sqrt((q*q*power).sum())/((N//2)**6*(1.-.95/np.log(N//2)))
            add=op.clock*(op.shift+lam*q*(mu-q))*w
        return op.gain*both+add,op.gain*(both if p.mode=="average" else now)+add

    def norms(w,weight):
        d=abs(w)**2*mult*weight
        return np.sqrt(np.array([(d*iq).sum(),d.sum()]))

    w=x/filt
    initial=norms(x,1.)
    old=[]; out=[x.copy()]
    count=0
    for t in range(steps):
        if t<p.start:
            k1,single=pair(w,t,True)
            k2,_=pair(r*(w-ext+.5*h*k1)+ext,t,True)
            k3,_=pair(r*(w-ext)+ext+.5*h*k2,t,True)
            k4,_=pair(E*(w-ext)+ext+h*r*k3,t,True)
            new=ext+E*(w-ext)+h/6.*(E*k1+2.*r*(k2+k3)+k4)
        else:
            _,single=pair(w,t)
            hist=[(w,single),*old]
            new=ext+sum(E**(j+1)*(a[j]*(y-ext)+h*b[j]*R)
                        for j,(y,R) in enumerate(hist))
        old=[(w,single),*old[:len(a)-2]]
        if not np.isfinite(new).all() or np.max(abs(new*filt))>1.e4:
            raise Failed(t+1,"candidate exceeded peak before projection")
        bound=op.fade*norms(w,op.guard)+np.array([.25,1.])*op.load
        measured=norms(new,op.guard)
        factor=min(1.,*np.divide(bound,measured,out=np.ones_like(bound),where=measured>0.))
        count+=int(factor<1.)
        w=new*factor if p.guard else new
        if (t+1)%p.k==0 and np.any(norms(w*filt,1.)>10.*initial):
            raise Failed(t+1,"output passed 100 times initial energy or enstrophy")
        out.append(w*filt)
    return np.array(out),count
