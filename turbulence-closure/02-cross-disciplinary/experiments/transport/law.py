"""Fixed coefficients for a bounded, diagonally rescaled Fourier drift.

The inference path reads compact training summaries, never a fine trajectory.
"""
from dataclasses import dataclass
from pathlib import Path
from numbers import Integral
import sys
import numpy as np
from profile_fit import HERE,SOURCES,SIZES,load,read
from transfer import grid
from run_kf import H

DT={"case1":.25,"kf":H}
NU={"case1":1./20000.,"kf":.001}
AXIS={"case1":0,"kf":1}
RINGS=("line","ring")
METHODS=("flux","joint","positive","visible","jh","ngm6","ngm4","edge",*RINGS)
MULTISTEP={
    "if4":(np.array([9/8,0.,-25/32,21/32]),
           np.array([583.,-707.,517.,-33.])/256.),
    "wide4":(np.array([2336.,-138.,-1861.,1711.])/2048.,
             np.array([37303.,-45603.,35925.,-1057.])/16384.),
}


@dataclass(frozen=True)
class Model:
    method: str
    k: int
    cap: float=.14
    guard: bool=True
    rate: float=1.      # multiply only the calibrated extra drift
    A: float=2.         # parameter of Jansen--Held
    every: int=1        # refresh rate for the prediction of the outer band
    mapping: str="clock"
    scheme: str="if4"
    angular: bool=False
    folded: bool=False

    def __post_init__(self):
        if (self.method not in METHODS or self.mapping not in ("clock","symmetric","advection")
                or self.scheme not in (*MULTISTEP,"rk4")
                or not 4<=self.k<=10000 or not isinstance(self.k,Integral) or self.k%4
                or self.every not in (1,2,4) or self.every!=1 and
                          (self.method not in RINGS or self.scheme=="rk4")
                or not .8<=self.A<=4 or self.A!=2. and self.method!="jh"
                or not .125<=self.rate<=2. or not 0<=self.cap<=2
                or self.method in ("visible","ngm4","ngm6","jh") and self.rate!=1.):
            raise ValueError("invalid propagation settings")
        if self.angular and self.method not in ("joint",*RINGS):
            raise ValueError("only the calibrated two-direction models have angular estimates")
        if self.mapping=="symmetric" and self.method in RINGS:
            raise ValueError("symmetric transformation needs a visible-only model")
        if self.folded and self.method!="line":
            raise ValueError("folding is exact only for the single layer")

    def base(self):
        return ("fast" if self.method=="ring" else self.method
                if self.method in ("line","jh","ngm4","ngm6") else "visible")

    def fft_count(self,n,frames):
        """Number of 3N/2 real-FFT equivalents, including all starting stages."""
        if n not in SIZES or frames<0 or not isinstance(frames,Integral):
            raise ValueError("accounting")
        s=self.k*frames
        calls=(4*s if self.scheme=="rk4" else s+3*min(s,3))
        base={"ngm4":15,"ngm6":19}.get(self.method,5)
        work=calls*base
        if self.method in RINGS and frames:
            gates=calls if self.scheme=="rk4" else 13+(s-4)//self.every
            work+=(2.+4./(3*n//2) if self.folded else 4.)*gates
            if self.method=="ring":
                work*=(25./24.)**2*np.log(25.*n/16)/np.log(1.5*n)
        return float(work)


def ring_fit(src,n,method):
    rows=[r for r in read(HERE/"ring_fit"/"layers.csv")
              if r["source"]==src and int(r["n"])==n and r["method"]==method]
    g=np.array([float(r["gain"]) for r in rows])
    d=np.array([float(r["extra"]) for r in rows])
    if ([int(r["normal"]) for r in rows]!=list(range(n//2))
           or not np.all((g>=.5)&(g<=1.)&(d>=-.05)&np.isfinite(d)) or g[0]!=1. or d[0]!=0.):
        raise ValueError("corrupt band parameters")
    return g,d


def split(src,n,p):
    if src not in SOURCES or n not in SIZES:
        raise ValueError("unrecognized configuration")
    x,y,q,iq=grid(n)[:4]
    a=np.maximum(x,abs(y)).astype(int)
    m=(a>0)&(a<n//2)
    g=np.ones_like(q)
    d=np.zeros_like(q)
    if p.method in ("joint","flux","positive"):
        r=load(src,n,"flux" if p.method=="flux" else "joint")
        g[m],d[m]=r.gain[a[m]],r.extra[a[m]]
        if p.method=="positive":
            d=np.maximum(d,0.)
    elif p.method in RINGS:
        r,s=ring_fit(src,n,p.method)
        g[m],d[m]=r[a[m]],s[a[m]]
    elif p.method=="edge":
        # Same shape as contour.py. This variant uses fixed S=4.5.
        K=n//2
        d[m]=4.5*K**1.5/80*2/(1.+3.**((K-1.-a[m])*(32./K)**.2))
    elif p.method=="jh":
        # Add back this linear part inside the nonlinear evaluation. The
        # instantaneous semidiscrete equations remain exactly Jansen--Held.
        r=load(src,n)
        d[m]=(2./p.A)**1.5*r.jh_lambda*q[m]*(q[m]-r.jh_gamma)
    if p.angular:
        rows=[r for r in read(HERE/"fit"/"angular.csv") if r["source"]==src and
              int(r["n"])==n and r["method"]==p.method]
        if [int(r["normal"]) for r in rows]!=list(range(n//2)):
            raise ValueError("incomplete directional profile")
        center,slope=(np.array([float(r[key]) for r in rows]) for key in ("center","slope"))
        d[m]+=slope[a[m]]*(a[m]**2*iq[m]-center[a[m]])
    return g,np.maximum(p.rate*d,-.05)


@dataclass(frozen=True)
class Operators:
    clock: np.ndarray
    sigma: np.ndarray
    gain: np.ndarray
    shift: np.ndarray
    decay: np.ndarray
    force: np.ndarray
    guard: np.ndarray
    fade: float
    load: float


def scalar(src,n,p):
    """All arrays are Fourier diagonals in the physical time units of the archive."""
    g,d=split(src,n,p)
    h=DT[src]/p.k
    x,y,q,iq=grid(n)[:4]
    m=(q>0)&(np.maximum(x,abs(y))<n//2)
    r=np.ones_like(q)
    if p.cap:
        r=(1.+(q*(h/p.cap)**2)**8)**(-1./16.)
    clock=r if p.mapping=="clock" else np.ones_like(r)
    sigma=np.sqrt(r) if p.mapping=="symmetric" else np.ones_like(r)
    psi=sigma if p.mapping=="symmetric" else r
    gain=g*psi
    # Symmetric multipliers appear on both sides of the Galerkin bracket.
    weight=1./(g if p.mapping=="symmetric" else gain)
    rate=clock*(.1+NU[src]*q+d)
    force=np.zeros_like(q)
    if AXIS[src]:
        force[4,0]=force[-4,0]=-2.
    else:
        force[0,4]=-2.
    force*=clock
    # JH has net non-positive drift in both budgets before the constant
    # preconditioning. Ignore its nominal splitting in the norm envelope.
    bound=clock*(.1+NU[src]*q) if p.method=="jh" else rate
    decay=bound[m].min()
    fade=np.exp(-decay*h)
    rho=np.sqrt(np.sum(weight*force**2*(1.+(x>0))))
    load=-rho*np.expm1(-decay*h)/decay
    if p.method in ("ngm4","ngm6"):
        filt=np.exp(-q*(4.*np.pi/n)**2/24.)
        force*=filt
        weight/=filt**2
    if np.any(rate<=0) or not np.isfinite(gain).all() or not 0.<fade<1.:
        raise ArithmeticError("invalid integration table")
    return Operators(clock,sigma,gain,d,rate,force,weight,float(fade),float(load))


def table(src,n,p):
    op=scalar(src,n,p)
    h=DT[src]/p.k
    E=np.exp(-h*op.decay)
    R=np.exp(-.5*h*op.decay)
    F=-np.expm1(-h*op.decay)*op.force/op.decay
    rows=np.ascontiguousarray([E,R,F,op.gain,op.shift,op.clock,op.guard])
    return op,rows
