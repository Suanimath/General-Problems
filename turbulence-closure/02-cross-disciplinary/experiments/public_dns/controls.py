"""Additional same-frame controls. Adaptations, not published scores.

See ../../PRIOR-ART.md for the specific links to related work.
"""
import numpy as np
from fields import (grid,ft,inv,resize,velocity_vorticity,outer,product,geometry,
                    transfers)
from model import budget,complete,symbols,tail


def highpass_estimates(wh):
    """Compare an uncentered quadratic term to a centered high-pass product."""
    n=wh.shape[0]
    g=grid(n)[-1]
    raw=wh/g
    low=velocity_vorticity(wh)
    ll=g*product(velocity_vorticity(raw),n,3*n//2)
    base=inv(ll)-outer(inv(low))
    d=low*(1.-g)
    extra=g*product(d,n,3*n//2)-product(d*g,n,3*n//2)
    yield "hp",base+inv(extra)
    # Germano-style test at half resolution, using only the available modes.
    m=n//2
    gs=grid(m)[-1]
    volume=3*m//2
    vsmall=resize(raw,m)
    small=velocity_vorticity(vsmall)
    geo=geometry(gs*vsmall)
    hp=small*(gs*(1.-gs))
    truth=gs*product(velocity_vorticity(raw),m,3*n//2)
    partial=gs*product(small,m,volume)
    unit=gs*product(hp,m,volume)-product(hp*gs,m,volume)
    p0=transfers(inv(truth-partial),geo)[0]
    p1=transfers(inv(unit),geo)[0]
    den=np.sum(p1*p1)
    c=max(0.,np.sum(p1*p0)/den) if den else 0.
    yield "hp_dynamic",base+inv(c*extra)


def convection_sideband(raw,n):
    """A 2-D high-pass convection completion with a global velocity norm."""
    m=raw.shape[0]
    x,y=grid(m)[:2]
    g=grid(n)[-1]
    small=resize(raw,n)
    dh=resize((1-g)*small,m)
    du,dv=inv(velocity_vorticity(dh)[:2])
    u,v=inv(velocity_vorticity(raw)[:2])
    fx=-1j*(x*ft(du*u)+y*ft(dv*u))
    fy=-1j*(x*ft(du*v)+y*ft(dv*v))
    r=np.maximum(x,np.abs(y))/(n//2)
    guess=1j*(x*fy-y*fx)*((r>=1)&(r<17/16))
    # The velocity recovery carries out the solenoidal projection.
    den=np.linalg.norm(inv(velocity_vorticity(guess)[:2]))
    scale=.5*np.hypot(np.linalg.norm(du),np.linalg.norm(dv))/den if den else 0.
    return scale*guess


def regularizers(wh):
    n=wh.shape[0]
    m=n*25//16
    g=grid(n)[-1]
    raw=resize(wh/g,m)
    z0,cov=complete(raw,n,17/16,1.5,1/16,1.5,tail(wh))
    d,remove,dx,dy,_=symbols(n,m,1.5,17/16)
    ax,ay=inv(dx*d*raw),inv(dy*d*raw)
    r=ax**2+ay**2
    eps=r.mean()/16
    if not eps:
        for name in ("TV","TV_matched","convective","conv_matched"):
            yield name,np.zeros((5,n,n))
        return
    a=np.sqrt(eps/(eps+r))
    tv=1.5*remove*(dx*ft(ax*a)+dy*ft(ay*a))/np.mean((a+a**3)/2)
    conv=convection_sideband(raw,n)
    vv=outer(inv(velocity_vorticity(wh)))
    def closure(z):
        t=g*resize(ft(outer(inv(velocity_vorticity(raw+z)))+cov),n)
        budget(wh,t)
        return inv(t)-vv
    def norm(z):
        return np.linalg.norm(inv(velocity_vorticity(z)[:2]))
    target=norm(z0)
    # Matching a model-based energy is diagnostic and costs extra transforms.
    for name,matched,z in [("TV","TV_matched",tv),("convective","conv_matched",conv)]:
        yield name,closure(z)
        length=norm(z)
        yield matched,closure(z*target/length if length else z)
