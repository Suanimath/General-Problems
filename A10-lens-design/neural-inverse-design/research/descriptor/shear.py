"""Relax a complete d-line matrix to its action on a reference ray.

In the right half's OUTSIDE-to-INSIDE coordinates, use the actual outgoing
paraxial reference ray, with its slope negated. Its height need not be unity.
"""
import half_map as hm
import numpy as np
from base_dg import require,FIXED

def action(a,x):
    A,B,C,D=np.moveaxis(a,-1,0)
    h,p=np.moveaxis(np.asarray(x),-1,0)
    return np.stack([A*h+B*p,C*h+D*p],axis=-1)

def ray_for_right(a,b):
    m=hm.para(a,b)
    return np.stack([m[...,0],-m[...,2]],axis=-1)

def factor(target,variables,gap,n,incident=(1.,0.),strict=True):
    """Six internal coordinates plus one independent gap. Enforce Hx exactly."""
    sh=np.asarray(variables)
    n=np.asarray(n)
    z=np.zeros(np.broadcast_shapes(sh.shape[:-1],n.shape[:-1],np.shape(gap)))
    h=np.stack(np.broadcast_arrays(z,*np.moveaxis(sh[...,:3],-1,0),z,
          sh[...,3],gap,sh[...,4],sh[...,5],*np.moveaxis(n,-1,0)),axis=-1)
    A,B,C,D=np.moveaxis(hm.matrix(h),-1,0)
    u,v=np.moveaxis(np.asarray(incident),-1,0)
    y,w=np.moveaxis(action(target,incident),-1,0)
    ok=(np.abs(B*u)>1.e-8)&(np.abs(y)>1.e-8)
    if strict:require(np.all(ok),'singular reference action')
    with np.errstate(divide='ignore',invalid='ignore'):
        p=(A*u+B*v-y)/(B*u)
        q=(C*u+D*(v-p*u)-w)/y
        c0=100.*p/(n[...,0]-1.);c4=100.*q/(1.-n[...,2])
    h=np.broadcast_to(h,np.shape(c0)+(18,)).copy()
    h[...,0]=c0;h[...,4]=c4
    return np.where(np.asarray(ok)[...,None],h,np.nan)

def refit(h,n,incident=(1.,0.),power=.8,length=.4,gap=None):
    trial=hm.refit(h,n,power,length)
    return factor(hm.matrix(h),hm.variables(trial),h[...,6]if gap is None else gap,n,incident,False)

def inv(a):
    return np.stack([a[...,3],-a[...,1],-a[...,2],a[...,0]],axis=-1)
def shear_amount(a,b):
    """a and b must have equal first columns and be unimodular."""
    u=hm.product(inv(a),b)
    require(np.max(abs(u[...,[0,2,3]]-[1.,0.,1.]))<2.e-9,'not a translation')
    return u[...,1]
def state(a,b,x,y):
    m=hm.para(a,b)
    left=shear_amount(hm.matrix(a),hm.matrix(x))
    right=shear_amount(m,hm.para(a,y))
    q=hm.para(x,y)
    total=hm.product(m,hm.translation(left+right))
    f=-1./m[...,2]
    return dict(left=left,right=right,f=f,bfl=f*m[...,0],
           err=np.max(abs(q-total)),f_error=np.max(abs(1./q[...,2]+f)))
def coefficient(right,f,defocus):
    return -defocus*right/(f*f)

