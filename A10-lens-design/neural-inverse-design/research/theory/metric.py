"""Complex-step derivatives on locally constant visibility branches."""
import numpy as np
from verify import grid,pupil,dot

def residual(a,ref):
    pts,w=grid(8,8,.5)
    h=np.repeat([0,7,14,21],len(w))
    pts,w=np.tile(pts,4),np.tile(w,4)
    theta=np.arctan(h/50.)
    v=np.column_stack([np.cos(theta),-np.sin(theta),np.zeros(len(h))])
    x=np.column_stack([np.zeros(len(w)),pts.real+pupil(ref)[1]*theta,pts.imag])-v
    old=1.
    for c,d,n,r in a:
        n,r,d=n.real,r.real,d.real
        b=v[:,0]-c*dot(x,v)
        q=c*dot(x,x)-2*x[:,0]
        disc=b*b-c*q
        t=q/(b+np.sqrt(disc+0j))
        x=x+t[:,None]*v
        normal=c*x
        normal[:,0]-=1
        cos=-dot(v,normal)
        eta=old/n
        k=1-eta**2*(1-cos**2)
        ok=(disc.real>0)&(t.real>=0)&(dot(x[:,1:],x[:,1:]).real<r*r)&(cos.real>0)&(k.real>0)
        v=eta*v[ok]+(eta*cos[ok]-np.sqrt(k[ok]))[:,None]*normal[ok]
        v/=np.sqrt(dot(v,v))[:,None]
        x,w,h=x[ok],w[ok],h[ok]
        x[:,0]-=d
        old=n
    t=-x[:,0]/v[:,0]
    if not np.all(t.real>=0): raise ValueError('image behind ray')
    y=(x+t[:,None]*v)[:,1:]
    out=[]
    for m in (0,7,14,21):
        z=y[h==m]
        weights=w[h==m]
        area=400*np.pi*weights.sum()
        if area<=0: raise ValueError('empty field')
        center=np.average(z,axis=0,weights=weights)
        scale=area*1000/(4*5000*51.01)+1.
        out.extend(((z-center)*np.sqrt(scale*weights[:,None]/weights.sum())).ravel())
        if m: out.append(np.sqrt(.01/(6*51.01))*(center@center-m*m))
    return np.array(out)

def differential(a,ref,Q):
    def direction(col):
        b=a.astype(complex)
        b[:,0]+=1j*1e-18*1e-4*col
        return residual(b,ref).imag/1e-18
    return np.column_stack([direction(q) for q in Q.T])

def adapt(f,ref,mode):
    R=differential(f.a,ref,f.jac)
    _,s,v=np.linalg.svd(R,full_matrices=False)
    scale=np.maximum(s,s[0]/20)
    transform=v.T.copy()
    if mode=='E': transform*=scale[-1]/scale
    f.transform=f.transform@transform
    f.jac=f.jac@transform
    return dict(singular=s.tolist(),cond_regularized=float(np.linalg.cond(np.diag(scale)@v@transform)**2),
                cond_raw=float(np.linalg.cond(R@transform)**2))
