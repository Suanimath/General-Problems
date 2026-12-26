"""Independent algebra for the two-direction boundary of a 3K x 3K grid."""
import numpy as np


def component(v):
    """Return unnormalized DFT at +K along last axis by summing residue classes."""
    m=v.shape[-1]
    if m%3 or not np.isrealobj(v):
        raise ValueError("real field on 3K")
    a,b,c=(v[...,i::3].sum(axis=-1) for i in range(3))
    return a-.5*(b+c)+(.5j*np.sqrt(3.))*(c-b)


def rings(v):
    """Extract exactly the coefficients that can be consumed by line_prep."""
    m=v.shape[-1]
    if v.ndim<2 or v.shape[-2]!=m:
        raise ValueError("expected a square")
    k=m//3
    u=np.fft.fft(component(v),axis=-1)
    w=np.fft.fft(component(v.swapaxes(-2,-1)),axis=-1)
    a=np.zeros((*v.shape[:-2],m,m//2+1),complex)
    i=np.arange(-k,k+1)%m
    a[...,i,k]=u[...,i]
    a[...,k,:k]=w[...,:k]
    a[...,-k,:k]=w[...,(-np.arange(k))%m].conj()
    return a
