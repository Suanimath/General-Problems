"""A two-invariant model for the unresolved band, computed from visible data only."""
from dataclasses import dataclass
from numbers import Integral
import numpy as np
from scipy.special import kve

DRAG=.1
VISCOSITY={"kf":.001,"case1":.00005}


@dataclass(frozen=True)
class Shells:
    D: float        # diffusivity per half-time derivative of doubled enstrophy
    c: float        # one angular approximation to q/j^2
    nu: float
    K: int
    drag: float=DRAG

    def __post_init__(self):
        if (not isinstance(self.K,Integral) or self.K<8 or self.K%4 or
              not (np.isfinite([self.D,self.c,self.nu,self.drag]).all() and self.D>0.
                   and self.nu>0. and self.drag>=0 and 1.<=self.c<=2.)):
            raise ValueError("invalid scale parameters")

    def g(self,j):
        # Positive conductance at the interface j | j+1. Stable at large j.
        return 2.*self.D*(j*(j+1.))**2/(2.*j+1.)

    def load(self,j):
        return j*(self.drag+self.c*self.nu*j*j)

    def continuum(self,h):
        if h<=0 or not np.isfinite(h):
            raise ValueError("positive boundary only")
        rho=np.sqrt(1.+self.drag/self.D)
        z=h*np.sqrt(self.nu*self.c/self.D)
        A=self.D*(1.+rho+z*kve(rho-1.,z)/kve(rho,z))
        theta=(1.-2.*self.D/A)/(self.c*h*h)
        return A,theta

    def bracket(self,stop):
        """Open and grounded ends are lower and upper bounds. Neither is fitted."""
        if not isinstance(stop,Integral) or stop<self.K:
            raise ValueError("missing exterior")
        lo,hi=0.,self.g(stop)
        for i in range(stop-1,self.K-2,-1):
            g=self.g(i)
            t=self.load(i+1)
            lo=g*((t+lo)/(g+t+lo))
            hi=g*((t+hi)/(g+t+hi))
        return lo,hi

    def exact(self):
        end=self.K
        # Use a deterministic relative accuracy, independent of the data set.
        for _ in range(14):
            lo,hi=self.bracket(end)
            if not (0.<lo<=hi*(1.+1.e-13) and np.isfinite(lo+hi)):
                raise ArithmeticError("inconsistent exterior elimination")
            if abs(hi-lo)<=lo*2.e-14:
                center=.5*(hi+lo)
                theta=(1./(self.K-1)**2-2.*self.D/center)/self.c
                if not 0.<theta<=1./(self.c*self.K**2):
                    raise ArithmeticError("invalid enstrophy to energy conversion")
                return center,theta,lo,hi,end
            end*=2
        raise ArithmeticError("exterior not resolved")

    def extension(self):
        """Positive continuation relative to u(K-1), used to distribute the sink."""
        h=self.K-1
        Y=self.exact()[0]
        tube=np.zeros(self.K)
        tube[h]=1.
        for j in range(h-1,0,-1):
            ratio=self.g(j)/(self.g(j)+self.load(j+1)+Y)
            Y=(self.load(j+1)+Y)*ratio
            tube[j]=tube[j+1]*ratio
        return tube


@dataclass(frozen=True)
class Fit:
    shells: Shells
    weights: np.ndarray
    Dnum: float
    Dden: float
    indicator: float


def geometry(K):
    a,b=np.indices((K,K),dtype=float)
    q=a*a+b*b
    iq=np.divide(1.,q,out=np.zeros_like(q),where=q>0.)
    return a,b,iq


def estimate(power,transfer,nu):
    """No target/fine projected RHS or hidden power used here."""
    K=len(power)
    if (power.shape!=(K,K) or np.shape(transfer)!=(K,) or np.any(power<0) or
            not np.isfinite(power).all() or not np.isfinite(transfer).all() or
            np.triu(power,1).any() or np.any(power[0]) or abs(transfer.sum())>1.e-9):
        raise ValueError("bad visible statistics")
    a,b,iq=geometry(K)
    # Weakly average over interfaces in the interior of the observed spectrum.
    j=np.arange(1,K-1)
    cut=(j+.5)/K
    psi=np.where((cut>.5)&(cut<13./16.),np.sin(np.pi*(cut-.5)*3.2)**2,0.)
    flow=-np.cumsum(transfer)[j]
    U=power.sum(axis=1)[1:]/np.arange(1,K)
    X=-2.*np.diff(U)*(j*(j+1.))**2/(2.*j+1.)
    numerator=float(psi@flow);denominator=float(psi@X)
    if not (numerator>0. and denominator>0.):
        raise ArithmeticError("nonforward calibration or no identifiable transport")
    D=numerator/denominator
    use=(a>=3*K//4)&(a>0)
    s=(power*use).sum()
    if not s>0:
        raise ArithmeticError("no resolved angular information")
    c=1.+(power*use*(b/np.maximum(1.,a))**2).sum()/s
    profile=np.zeros(K)
    # Slopes across a face are weighted by the carried cross-face velocity variance.
    for r in range(1,K//4+1):
        profile[K-r]=np.sum(power*iq**2*((a>=r)*(b*b+(c-1.)*a*a)
                                        +(b>=r)*(a*a+(c-1.)*b*b)))
    if not profile.sum()>0:
        raise ArithmeticError("missing transverse motion")
    fit=Shells(D,float(c),nu,K)
    return Fit(fit,profile/profile.sum(),numerator,denominator,
               float(np.sqrt(power.sum())/32.))


def shape(fit):
    s=fit.shells
    j=np.arange(s.K)
    y,theta,*_=s.exact()
    local=np.divide(fit.weights*s.extension(),j,out=np.zeros(s.K),where=j>0)
    return y*local,theta


def dual(power,d,theta):
    """Match both exterior moments on the calibration record, if interior recapture is feasible."""
    K=len(d)
    if (power.shape!=(K,K) or np.any(d<0) or d[0] or np.any(power<0) or
         not np.isfinite(power).all() or not np.isfinite(d).all() or
         not 0.<=theta<=1./K**2):
        raise ValueError("invalid outer profile")
    _,_,iq=geometry(K)
    # Large and intermediate scales only. Keep the zero mode at zero.
    bulk=(np.arange(K)>0)&(np.arange(K)<=K//2)
    u=np.sum(power*bulk[:,None]*iq);m=np.sum(power*bulk[:,None])
    b=np.sum(power*d[:,None]);e=np.sum(power*d[:,None]*iq)
    if not (u>0 and b>0 and u*b>e*m and u>=m*theta):
        raise ArithmeticError("no independent leakage and return bands")
    lam=b*(u-theta*m)/(u*b-e*m)
    gain=b*(e-theta*b)/(u*b-e*m)
    if gain<0 or gain>DRAG*.5:
        raise ArithmeticError("calibration requires excessive or negative reinjection")
    adjusted=(lam*d-gain*bulk)
    return adjusted,float(lam),float(gain)


def build(power,transfer,nu):
    fit=estimate(power,transfer,nu)
    d,theta=shape(fit)
    u,scale,rate=dual(power,d,theta)
    return fit,dict(outward=d,paired=u),dict(theta=theta,multiplier=scale,return_rate=rate)
