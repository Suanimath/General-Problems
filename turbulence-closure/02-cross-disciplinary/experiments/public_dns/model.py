"""One-step band completion for filtered vorticity on periodic 2-D grids.

The only variable model input is the coarse filtered vorticity in Fourier
space. No flow parameters, past states, fitted truth or fine grid required.
"""
from functools import lru_cache
import numpy as np

from fields import grid, ft, inv, velocity_vorticity, product, outer, resize


@lru_cache(16)
def symbols(n, m, power, width):
    kx, ky, q, iq, _, _ = grid(m)
    K = n//2
    radius = np.maximum(kx, np.abs(ky))
    high = (radius >= K) & (radius < width*K)
    if width*K > m//2:
        raise ValueError("hidden band cannot include a padded Nyquist")
    d = (q/K**2)**(0.5*power)
    remove = np.divide(high, d, out=np.zeros_like(d), where=high)
    dx, dy = 1j*kx*np.sqrt(iq), 1j*ky*np.sqrt(iq)
    return d, remove, dx, dy, np.sqrt(q)*d/K


def complete(raw, n, width, power, threshold, gain=1.0, covariance=0.0):
    """Return missing vorticity and a pointwise rank-one covariance.

    raw is the deconvolved visible band on the synthesis grid.
    """
    m = raw.shape[0]
    d, remove, dx, dy, curl = symbols(n, m, power, width)
    ax, ay = inv(dx*d*raw), inv(dy*d*raw)
    r = ax*ax+ay*ay
    eps = threshold*r.mean()
    if eps == 0:
        return np.zeros_like(raw), 0.0
    gate = eps/(r+eps)
    # D* = -D in the frequency representation.
    update = dx*ft(gate*ax) + dy*ft(gate*ay)
    z = (gain/np.mean(gate*gate))*(remove*update)
    cov = 0.
    if covariance:
        # The corresponding solenoidal velocity is R_90 A/K.
        v = inv(curl*raw)
        cov = covariance*outer((ay/(n//2), -ax/(n//2), v))
    return z, cov


def rates(raw, rhs):
    """Derivatives of 1/2 <psi omega> and 1/2 <omega^2> in unfiltered space."""
    iq = grid(raw.shape[0])[3]
    v = (raw.conj()*rhs).real
    v[:, 1:-1] *= 2
    return (v*iq).sum(), v.sum()


def budget(wh, total, exponent=4, radius2=4.0):
    """Enforce dissipative deconvolved E,Z budgets, in place.

    total is the normalized Fourier transform of the filtered total products.
    Subtract a high-frequency stress and its matching vorticity flux.
    """
    n = wh.shape[0]
    kx,ky,q,iq,_,g = grid(n)
    raw = wh/g
    rhs = -(1j*kx*total[3] + 1j*ky*total[4])/g
    e,z = rates(raw, rhs)
    K = n//2
    limit = radius2*K*K
    if z <= 0 and limit*e <= z:
        return 0.
    profile = (np.maximum(kx,np.abs(ky))/K)**exponent
    a,b = rates(raw, q*profile*raw)
    if not b > 0:
        return 0.
    nu = max(0., z/b, (limit*e-z)/(limit*a-b))
    visc = nu*profile*wh
    total[0] += 2*kx*ky*iq*visc
    total[1] -= (kx*kx-ky*ky)*iq*visc
    total[2] -= 2*kx*ky*iq*visc
    total[3] -= 1j*kx*visc
    total[4] -= 1j*ky*visc
    return nu


def band(wh, *, width=1.0625, pad=1.5625, power=1.5, threshold=1/16,
         gain=1., covariance=.35, guard=True, exponent=4, radius2=4.,
         project=False, details=False):
    """Return [tau11,tau12,tau22,h1,h2] on the LES grid."""
    n = wh.shape[0]
    m = int(pad*n)
    g = grid(n)[-1]
    raw = resize(wh/g,m)
    z, cov = complete(raw, n, width, power, threshold, gain, covariance)
    total = resize(ft(outer(inv(velocity_vorticity(raw+z)))+cov),n)*g
    nu = budget(wh,total,exponent,radius2) if guard else 0.
    filtered = velocity_vorticity(wh)
    if project:
        tau = inv(total-product(filtered,n,3*n//2))
    else:
        tau = inv(total)-outer(inv(filtered))
    if details:
        return tau,z,total,nu
    return tau


def tail(wh, scale=1.75):
    """Extrapolate the visible velocity energy in consecutive square bands.

    Normalize by the velocity energy of the virtual covariance field.
    """
    n = wh.shape[0]
    kx,ky,q,iq,_,g = grid(n)
    K = n//2
    r = np.maximum(kx,np.abs(ky))/K
    en = (np.abs(wh/g)**2)*iq
    en[:,1:-1] *= 2
    weight = np.sum(en*(q/K**2)**2.5)
    last = np.sum(en[(r>=7/8)&(r<1.)])
    prev = np.sum(en[(r>=6/8)&(r<7/8)])
    if last==0 or weight==0:
        return 0.
    # Retain continuity if both edge bands vanish with a nonzero interior.
    return min(.75,scale*(last/weight)**2/max((prev-last)/weight,1/64))


def candidate(wh, *, project=False, details=False, gain=1.5, scale=1.75,
              guard=True, exponent=4, width=17/16, pad=25/16):
    """Score, covariance from two edge bands and a two-budget guard."""
    return band(wh,width=width,pad=pad,gain=gain,covariance=tail(wh,scale) if scale else 0.,
                guard=guard,exponent=exponent,project=project,details=details)


def compact(wh, *, coefficient=.125, pad=1.125, project=False):
    """Low-cost internal filter. Preserve the supplied LES field at output."""
    n = wh.shape[0]
    _,_,q,_,_,g = grid(n)
    response = g/np.sqrt(1+coefficient*np.minimum(1.,q/(n//2)**2))
    raw = velocity_vorticity(wh/response)
    ff = velocity_vorticity(wh)
    top = response*product(raw,n,int(n*pad))
    if project:
        return inv(top-product(ff,n,3*n//2))
    return inv(top)-outer(inv(ff))


@lru_cache(12)
def patch_symbols(n,m,width,coefficient):
    k=n//2
    x,y,q,_,_,_=grid(m)
    r=np.maximum(x,np.abs(y))/k
    # Squared norm of the two diagonal differences, each divided by sqrt(2).
    l2=2*(1-np.cos(2*np.pi*x/m)*np.cos(2*np.pi*y/m))
    unit=np.divide(1,np.sqrt(l2),out=np.zeros_like(l2),where=l2>1.e-14)
    d=(q/k**2)**.75
    invd=unit*((r>=1)&(r<width))/np.maximum(d,1.)
    q0,g=grid(n)[2],grid(n)[-1]
    response=g/np.sqrt(1+coefficient*np.minimum(1.,q0/k**2))
    return d*unit,invd,response


def patch(wh, *, pad=9/8, width=17/16, coefficient=.125, gain=1.25,
          project=False):
    """A cheaper directional score via two diagonals of a cell."""
    n=wh.shape[0]
    m=int(pad*n)
    if width*n>m:
        raise ValueError("invalid quadrature")
    d,invd,response=patch_symbols(n,m,width,coefficient)
    a=inv(resize(wh/grid(n)[-1],m)*d)
    u=np.roll(a,(1,1),axis=(0,1))-a
    v=np.roll(a,1,axis=0)-np.roll(a,1,axis=1)
    r=(u*u+v*v)/2
    eps=r.mean()/16
    if eps==0:
        return np.zeros((5,n,n))
    gate=eps/(eps+r)
    u*=gate
    v*=gate
    adj=(np.roll(u,(-1,-1),axis=(0,1))-u+np.roll(v,-1,axis=0)-np.roll(v,-1,axis=1))/2
    z=-(gain/np.mean(gate*gate))*ft(adj)*invd
    ext=resize(wh/response,m)+z
    top=response*resize(ft(outer(inv(velocity_vorticity(ext)))),n)
    ff=velocity_vorticity(wh)
    if project:
        return inv(top-product(ff,n,3*n//2))
    return inv(top)-outer(inv(ff))
