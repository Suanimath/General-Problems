"""Scoring-package gate for all public rays and physical footprint diagnostics."""
import numpy as np
from upstream import make,residual,WAVE,lo
from model import Spec,public_nodes
from dataclasses import asdict

def clearance(s,radii):
    """Smallest center/edge separation of pairs of coaxial spherical caps.
    For a singlet use a common clear radius on both surfaces. In air evaluate
    over the overlap of adjacent disks; at the plane stop extend the plane to
    the adjacent glass edge as a conservative mechanical diagnostic.
    """
    pair=[max(radii[i],radii[i+1]) for i in (0,2,5)]
    rad=[pair[0],pair[0],pair[1],pair[1],0.,pair[2],pair[2]]
    c=[t.c for t in s.surfaces]
    def sag(i,r):
        h=c[i]*r
        if abs(h)>=1: return None
        return r*h/(1.+np.sqrt(1-h*h))
    values=[]
    for i in range(6):
        r=max(rad[i],rad[i+1]) if i in (3,4) else min(rad[i],rad[i+1])
        a,b=sag(i,r),sag(i+1,r)
        values.append(None if a is None or b is None else s.surfaces[i].thickness+min(b-a,0.))
    return dict(semi=pair,gaps=values,cap_ok=all(v is not None and v>0 for v in values),
                min_gap=min(values) if None not in values else None)

def original(x,opt=None):
    if opt is None:opt=make()
    r=residual(opt,x)
    s=opt.system_at(x)
    a=s.surfaces[4].semi_diameter
    nodes=public_nodes()
    px=np.r_[0.,nodes[:,0]]
    py=np.r_[0.,nodes[:,1]]
    frames=[]
    for wavelength in WAVE:
        sw=lo._at_wavelength(s,wavelength)
        for h in lo._fields(sw,[0.,.7,1.]):
            bundle=sw.trace(sw.rays(h,px,py,aim=False),clip=False)
            frames.append(bundle.points[1:,:,:])
    q=np.concatenate(frames,axis=1)
    out=dict(merit=r@r,trace_ok=np.isfinite(q).all(),stop_radius=a)
    if not out['trace_ok']:return out
    radial=np.linalg.norm(q[:7,:,:2],axis=2)
    dz=np.diff(q[:,:,2],axis=0)
    out.update(forward=(dz>0).all(),min_dz=dz.min(),n_back=(dz<=0).sum(),
               n_stop_out=(radial[4]>a*(1.+1.e-9)).sum(),max_stop_ratio=max(radial[4])/a,
               counts=radial.shape[1],**clearance(s,radial.max(axis=1)))
    return out
