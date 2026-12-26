"""Metrics for the KF256 Gaussian-filtered coarse trajectories."""
import numpy as np
from run_kf import grid

FIELDS=("energy","enstrophy","tail_E","tail_Z","flatness","max_abs")
ERRORS=("vorticity","velocity","cc","spec_E","spec_Z")


def dot(a,b):
    return float((a[:,0].real*b[:,0].real+a[:,0].imag*b[:,0].imag).sum()+
                 2*np.vdot(a[:,1:],b[:,1:]).real)


def rel(a,b):
    return np.linalg.norm(a-b,axis=-1)/np.linalg.norm(b,axis=-1)


def shells(w):
    n=len(w)
    _,_,q,iq,_,_=grid(n)
    ids=np.rint(np.sqrt(q)).astype(int)
    z=np.abs(w)**2
    z[:,0]*=.5
    return np.array([np.bincount(ids.ravel(),weights=v.ravel()) for v in (z*iq,z)])


def diagnostic(w):
    n=len(w)
    spec=shells(w)
    a=np.fft.irfft2(w,norm="forward")
    e,z=spec.sum(axis=1)
    tail=spec[:,n//4+1:].sum(axis=1)
    scalars=(e,z,tail[0]/e,tail[1]/z,np.mean(a**4)/(4*z*z),np.max(abs(a)))
    return {k:float(v) for k,v in zip(FIELDS,scalars,strict=True)}


def compare(a,b):
    n=len(b)
    if a.shape!=b.shape:
        raise ValueError("resolution mismatch")
    iq=grid(n)[3]
    d=a-b
    z2=dot(b,b)
    sr=rel(shells(a)[:,1:n//2+1],shells(b)[:,1:n//2+1])
    return dict(vorticity=np.sqrt(dot(d,d)/z2),
                velocity=np.sqrt(dot(d*iq,d)/dot(b*iq,b)),
                cc=dot(a,b)/np.sqrt(dot(a,a)*z2),spec_E=sr[0],spec_Z=sr[1])


def window(a,b):
    if len(a)!=len(b) or len(a)<2:
        raise ValueError("unpaired windows")
    n=len(b[0])
    weights=np.ones(len(b))
    weights[[0,-1]]=.5
    def mean(x):
        return np.average(np.array([shells(w)[:,1:n//2+1] for w in x]),weights=weights,axis=0)
    e,z=rel(mean(a),mean(b))
    return dict(mean_E=e,mean_Z=z)
