"""Equivariant Fourier completion. Linear-size phase alignment and a 2N control."""
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/"public_dns"),str(HERE.parent/"rollout")]
from fields import (grid,resize,ft,inv,velocity_vorticity,outer)
from model import budget,tail,complete


@lru_cache(16)
def axes(n):
    return np.arange(n//2+1),np.rint(np.fft.fftfreq(n)*n).astype(int)


def unit(n,angles):
    x,y=axes(n)
    xx,yy=angles
    return np.exp(1j*xx*x)[None,:]*np.exp(1j*yy*y)[:,None]


def phase(n,shift,source_n=None):
    """Phase for a displacement in units of cells on source_n."""
    return unit(n,(2*np.pi/(source_n or n))*np.array(shift))


def mass_center(v):
    """Neighbor products of real-field rFFT modes with both Nyquists zero.

    Returns first Fourier coefficients of the unaliased squared field divided
    by its mean. The zero mode is required to vanish in this application.
    """
    c=v.conj()
    energy=(c*v).real
    mass=2*energy[:,1:].sum()+energy[:,0].sum()
    if mass==0:
        return 0j,0j
    # The missing negative-x half contains a copy of each ordered x edge.
    cx=2*np.sum(v[:,1:]*c[:,:-1])
    # y edge from -1 to 0 crosses the array seam. The opposite seam touches
    # the eliminated Nyquist row. Positive x columns represent two halves.
    links=v[1:]*c[:-1]
    totals=links.sum(axis=0)+v[0]*c[-1]
    cy=2*totals[1:].sum()+totals[0]
    return cx/mass,cy/mass


def align(v):
    rx,ry=mass_center(v)
    def taper(r):
        t=min(1.,4096*abs(r))
        return t*(2-t)
    return (np.angle(rx),np.angle(ry)),taper(rx)*taper(ry)


def predict(w,method):
    """Return physical stresses, latent spectrum, total products and diagnostics."""
    n=len(w)
    if n%32 or method not in ("aligned","twice","band"):
        raise ValueError("require a grid divisible by 32 and a known variant")
    m=25*n//16
    kx,ky,_,_,_,g=grid(n)
    v=w/g
    a=resize(v,m)
    gain=1.5
    mu=tail(w)
    weight=1.
    if method=="aligned":
        angles,weight=align(v)
        phase_m=unit(m,angles)
        z,_=complete(a*phase_m.conj(),n,17/16,1.5,1/16,gain*weight)
        z*=phase_m
    elif method=="twice":
        z,_=complete(resize(v,2*n),n,17/16,1.5,1/16,gain)
        z=resize(z,m)
    else:
        z,_=complete(a,n,17/16,1.5,1/16,gain)
    full=outer(inv(velocity_vorticity(a+z)))
    # Same covariance as the Riesz implementation without transporting the gate.
    high=resize(v*(grid(n)[2]/(n//2)**2)**1.25,m)
    full+=mu*outer(inv(velocity_vorticity(high)))
    total=resize(ft(full),n)*g
    nu=budget(w,total)
    tau=inv(total)-outer(inv(velocity_vorticity(w)))
    rhs=-1j*(kx*total[3]+ky*total[4])
    return tau,z,rhs,dict(mu=mu,nu=nu,taper=weight)
