"""Equivariant interpolation of the change made by replacing a rear lens group.
Only positions enter the fitting. No derivatives of traced rays are needed.
Coordinates on the stop are four-dimensional, not just the two pupil coordinates.
"""
import numpy as np
from functools import lru_cache
from scipy.linalg import qr
from kernel import rows,parax
from base_dg import EPD,FOV,FIXED,require
import half_map as hm
import split_rays as sr

@lru_cache(16)
def powers(k):
    return [(i-j,j-l,l)for i in range(k+1)for j in range(i+1)for l in range(j+1)]

def basis(U,k):
    """Polynomial order 2k+1. Two vector coefficients per scalar monomial."""
    X=U[...,:2];Q=U[...,2:]
    u=2.*np.sum(X*X,axis=-1)-1.;v=np.sum(X*Q,axis=-1);w=2.*np.sum(Q*Q,axis=-1)-1.
    def cheb(x):
        out=[np.ones_like(x),x]
        for i in range(2,k+1):out.append(2.*x*out[-1]-out[-2])
        return out
    a,b,c=map(cheb,(u,v,w))
    mono=np.stack([a[i]*b[j]*c[l]for i,j,l in powers(k)],axis=-1)
    # Interleave coefficients to keep all lower orders in a prefix.
    r=mono[...,None,:,None]*np.stack((X,Q),axis=-1)[...,None,:]
    return r.reshape(U.shape[:-1]+(2,-1))

def pupil_map(z,line):
    """Whiten a raw stop state using inverse *linear* ray propagation of
    one fixed front half. No real-ray derivatives or variable pupil shifts."""
    e=parax(z)[2]
    h=hm.product(hm.translation(FIXED[0]),hm.matrix(hm.half(z),line))
    a,b,c,d=hm.product(h,hm.translation(-e))
    m=np.array([[d,-b],[-c,a]])/np.array([[EPD*.5],[np.tan(np.deg2rad(FOV))]])
    return np.kron(m,np.eye(2))

def design(points,eps=1.):
    x,y,t=points.T
    h=np.arctan(np.tan(np.deg2rad(FOV))*eps*t)
    return np.ascontiguousarray(np.column_stack([x,y,np.sin(h),np.cos(h),np.tan(h)]))

@lru_cache(12)
def probes(k,oversample=1):
    """Deterministic QR row selection in the distortion-free limit.
    Selecting one coordinate of a beam makes its other coordinate available.
    The ray cost is the number of distinct probe rays, not the number of rows.
    """
    grid=.5-.5*np.cos(np.linspace(0.,np.pi,k+4))
    x,h,t=np.meshgrid(np.sqrt(grid),np.linspace(0.,np.pi,2*k+7),np.sqrt(grid),indexing='ij')
    x,h,t=x.ravel(),h.ravel(),t.ravel()
    Y=np.stack([x*np.sin(h),x*np.cos(h),np.zeros_like(t),t],axis=-1)
    A=basis(Y,k)
    a=A.reshape(-1,A.shape[-1])
    sel=qr(a.T,pivoting=True,mode='r')[1][:a.shape[1]]
    ix=np.unique(sel//2)
    # Optional leverage-residual refinement using a fixed oversampling factor.
    n=min(len(Y),int(np.ceil(oversample*len(ix))))
    if n>len(ix):
        chosen=ix.tolist()
        C=A[ix].reshape(-1,A.shape[-1])
        H=np.linalg.inv(C.T@C)
        for _ in range(n-len(ix)):
            scores=np.sum(a*(a@H),axis=1).reshape(-1,2).sum(axis=1)
            scores[chosen]=-np.inf
            i=np.argmax(scores);chosen.append(int(i))
            Z=H@A[i].T
            H=H-Z@np.linalg.solve(np.eye(2)+A[i]@Z,Z.T)
        ix=np.asarray(chosen)
    require(np.linalg.matrix_rank(A[ix].reshape(-1,a.shape[-1]))==a.shape[-1],'probe rank')
    return Y[ix][:,[0,1,3]].copy()

def changes(z,variants,line,beam,eps=1.):
    """Forward-only calibration. K rear groups in *forward* optical systems."""
    Y=sr.left(z,beam,line,diameter=EPD*eps)
    base=sr.right(z,Y,line)[0]
    change=np.stack([(sr.right(q,Y,line)[0]-base)[:,:2] for q in variants],axis=-1)
    U=(Y@pupil_map(z,line).T)/eps
    return U,change
def fit(U,change,k,threshold=1.e-11):
    m=basis(U,k)
    A=m.reshape(-1,m.shape[-1])
    q=change.reshape(len(A),-1)
    coef,_,rank,s=np.linalg.lstsq(A,q,rcond=threshold)
    return coef,dict(order=2*k+1,columns=len(s),rank=rank,condition=s[0]/s[rank-1],
              fit_error=np.sqrt(np.mean((A@coef-q)**2)),rays=len(U))
def predict(Y,Y0,coef,k):
    return np.einsum('...ik,kj->...ij',basis(Y,k)-basis(Y0,k),coef,optimize=True)

