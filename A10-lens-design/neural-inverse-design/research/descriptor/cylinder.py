"""Conservative equal outer radii within physical cemented groups.

An infeasible starting lens may have |cR|>1. Continue the sag analytically
with its tangent at a fixed slope, and force every optical face back inside
the supported range. Only the unextended geometry is used for evaluation.
"""
import numpy as np
def hinges(z,cover,grad,buff,margin,limit=.957):
    from dgopt import EYE,CI,DI,CURVED,GROUPS,OWNER,thickness
    q=cover[:,0]*(1.+buff)
    radii=np.array([a[np.argmax(q[a])] for a in GROUPS])[OWNER]
    c=np.zeros(11);c[CURVED]=.01*z[:10]
    def slope(surf,owner):
        u=c[surf]*q[owner]
        du=None
        if grad:
            du=.01*(q[owner]*(CI[surf]>=0))[:,None]*EYE[CI[surf]]
            du+=(c[surf]*(1.+buff))[:,None]*cover[owner,1:]
        return u,du
    def sag(surf,owner):
        u,du=slope(surf,owner)
        t=np.clip(u,-limit,limit)
        v=np.sqrt(1.-t*t)
        B=1./(v*(1.+v))
        A=t/(1.+v)+B*(u-t)
        S=q[owner]*A
        J=None if not grad else (A*(1.+buff))[:,None]*cover[owner,1:]+(q[owner]*B)[:,None]*du
        return S,J
    a=radii[:-1];b=radii[1:]
    m=np.where(q[a]<q[b],a,b)
    m[4]=a[4];m[5]=b[5]
    ix=np.arange(10)
    v,J=sag(ix,m);s,L=sag(ix+1,m)
    t,W=slope(CURVED,radii[CURVED])
    g=thickness(z)[:-1]+np.minimum(0.,s-v)
    h=np.r_[g-margin,limit-abs(t)]
    H=None
    if grad:
        D=EYE[DI[:-1]]*(DI[:-1]>=0)[:,None]+(v>s)[:,None]*(L-J)
        H=np.vstack([D,-np.sign(t)[:,None]*W])
    return h,H
