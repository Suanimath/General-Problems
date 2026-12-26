"""A mixed velocity-stress and Jacobian factorization. Arrays are ordered [y,x].

Continuous Fourier coefficients, no Nyquist modes. d=0 is plain advection.
For a Gaussian filter, d=1..3 adds terms through derivative order 2*d.
"""
from math import factorial as fac
import numpy as np


def variable(n,d,cells=2.):
    if (not isinstance(d,(int,np.integer)) or isinstance(d,(bool,np.bool_))
            or n<6 or n%2 or d not in range(4) or not 0<cells<=4.):
        raise ValueError("expected an even base grid, degree 0..3 and a positive filter")
    return (2*np.pi*cells/n)**2/24.


def planes(m,half):
    u=np.rint(np.fft.fftfreq(m)*m).astype(int)
    return np.broadcast_arrays((np.arange(m//2+1) if half else u)[None,:],u[:,None])


def features(n,m,d,cells=2.,half=True):
    s=variable(n,d,cells)
    x,y=planes(m,half)
    q=x*x+y*y
    f=np.divide(1j,q,out=np.zeros_like(x,complex),where=q!=0)
    terms=[]
    for a in range(d+1):
        terms.extend([x*f,y*f])
        f=f*(s*q/(a+1))
    return np.ascontiguousarray(terms)


def weights(n,d,cells=2.,half=True):
    s=variable(n,d,cells)
    x,y=planes(n,half)
    q=x*x+y*y
    out=[x*y,y*y-x*x]
    for j in range(1,d+1):
        out.append((-s*q)**j/(s*fac(j)))
    return np.ascontiguousarray(out,dtype=float)


def quadratics(rows):
    if len(rows) not in (2,4,6,8):
        raise ValueError("incomplete gradient pairs")
    x=rows[::2]
    y=rows[1::2]
    d=len(x)-1
    # The antisymmetric contraction can be reduced before entering physical space.
    a=b=0.
    rr=[]
    for m in range(d+1):
        v=0.
        for j in range(m+1):
            l=m-j
            a+=x[j]*x[l]-y[j]*y[l]
            b+=x[j]*y[l]
            if m<d:
                v+=(l+1)*(x[j]*y[l+1]-y[j]*x[l+1])
        if m<d:
            rr.append(v+(rr[-1] if rr else 0.))
    return np.stack([a,b,*rr[::-1]])


def spectrum(w):
    w=np.asarray(w,dtype=np.complex128)
    if (w.ndim!=2 or len(w)<7 or w.shape[0]!=w.shape[1]
            or w[0,0]!=0 or not np.isfinite(w).all()):
        raise ValueError("invalid zero mean field")
    return w


def calculate(w,d,cells=2.,outer=False):
    """Accept a complete square [-K,K]^2 and return only the strict interior.

    w is indexed by signed indices modulo n+1 (so +K and -K are distinct).
    The non-polynomial closure determining the optional outer layer is upstream.
    """
    w=spectrum(w)
    n=len(w)-1
    variable(n,d,cells)
    k=n//2
    if not np.allclose(w,np.roll(w[::-1,::-1],(1,1),axis=(0,1)).conj(),atol=1.e-14,rtol=1.e-14):
        raise ValueError("non-Hermitian field")
    if not outer and (np.any(w[k:k+2,:]) or np.any(w[:,k:k+2])):
        raise ValueError("undeclared boundary modes")
    m=3*k
    x,y=planes(n+1,False)
    v=np.zeros((m,m),complex)
    v[y%m,x%m]=w
    rows=np.fft.ifft2(v*features(n,m,d,cells,False),norm="forward").real
    t=np.fft.fft2(quadratics(rows),norm="forward")
    inside=np.maximum(abs(x),abs(y))<k
    out=np.zeros_like(w)
    a,b=x[inside],y[inside]
    out[inside]=(weights(n,d,cells,False)[:,b%n,a%n]*t[:,b%m,a%m]).sum(axis=0)
    return out


def exhaustive(w,d,cells=2.):
    """Slow ordered triads with the original Gaussian Taylor kernel, no FFTs."""
    w=spectrum(w)
    n=len(w)-1
    limit=n//2
    a=2*variable(n,d,cells)
    g=range(-limit,limit+1)
    out=np.zeros_like(w)
    for x in g:
        for y in g:
            if not w[y,x]:
                continue
            for u in g:
                for v in g:
                    if not w[v,u] or max(abs(x+u),abs(y+v))>=limit:
                        continue
                    s=-a*(x*u+y*v)
                    q=sum(s**j/fac(j) for j in range(d+1))
                    out[y+v,x+u]+=(y*u-x*v)/(x*x+y*y)*q*w[y,x]*w[v,u]
    return out
