"""A fixed fourfold-symmetric dissipation profile, no extra Fourier transforms."""
import numpy as np


def weights(normal,k):
    """normal=max(|kx|,|ky|), k=N/2. Interpolate the last few grid layers."""
    r=k-np.asarray(normal)
    p=(32/k)**.2
    shape=np.exp(np.log(3.)*(1.-r)*p)
    phi=(k**1.5/80)*2*shape/(1.+shape)
    attenuation=2./(1.+np.exp(np.log(2.)*(r-1.)))
    return tuple(np.where((r<k)&(r>=1),a,0.) for a in (phi,attenuation))


def contour(n,pad,mod=0.):
    if not 0<=mod<1. or pad<n:
        raise ValueError("grid or attenuation")
    y=np.rint(np.fft.fftfreq(pad,d=1/pad))[:,None]
    x=np.rint(np.fft.rfftfreq(pad,d=1/pad))[None,:]
    shape,mask=weights(np.maximum(abs(y),x),n//2)
    return shape,np.sqrt(1.-mod*mask)


def gain(a):
    if a<=0:
        raise ValueError("Jansen--Held A must be positive")
    return (a/2.)**(-1.5)
