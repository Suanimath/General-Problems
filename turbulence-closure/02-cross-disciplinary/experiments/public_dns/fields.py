"""A priori diagnostics on the 2D DNS of Jakhar et al. 2026.

Axes [y,x]. Fourier coefficients are normalized by grid area.
Models receive only the filtered modes. All calculations use double precision.
"""
from functools import lru_cache
import math
from pathlib import Path
import h5py
import numpy as np
from scipy import fft

SIZES = {1: 128, 2: 128, 3: 512, 4: 512}
DNS = {1: 1024, 2: 1024, 3: 1024, 4: 2048}


def case_samples(directory, case, split, ids):
    """MATLAB v7.3 stores dimensions in reversed order in HDF5."""
    path = Path(directory) / f"Case{case}-{split}.mat"
    count = 100 if split == "train" else 20
    ids = list(ids)
    if not all(0 <= i < count for i in ids):
        raise ValueError("index out of range")
    with h5py.File(path) as h:
        a = h["Omega"]
        if sorted(a.shape) != [count, DNS[case], DNS[case]]:
            raise ValueError((path, a.shape))
        axis = a.shape.index(count)
        if axis != 0 and len(ids) > 1:
            a = np.moveaxis(a[...], axis, 0)
            axis = 0
        for idx in ids:
            sl = [slice(None)] * 3
            sl[axis] = idx
            z = np.ascontiguousarray(a[tuple(sl)].T, dtype=np.float64)
            if not np.all(np.isfinite(z)):
                raise ArithmeticError("non-finite data")
            yield idx, z


def ft(a):
    return fft.rfft2(a, norm="forward", workers=1)


def inv(ah):
    return fft.irfft2(ah, norm="forward", workers=1)


def outer(a):
    u,v,w = a
    return np.stack((u*u, u*v, v*v, u*w, v*w))


def resize(ah, n):
    """Truncate or extend an rfft2, zeroing participating Nyquists."""
    src = ah.shape[-2]
    if src%2 or n%2 or ah.shape[-1] != src//2+1:
        raise ValueError("require square even grids in rfft2 format")
    m = min(src, n)//2
    out = np.zeros(ah.shape[:-2]+(n,n//2+1),dtype=ah.dtype)
    out[..., :m, :m] = ah[..., :m, :m]
    out[..., 1-m:, :m] = ah[..., 1-m:, :m]
    return out


@lru_cache(16)
def grid(n):
    kx = fft.rfftfreq(n, d=1/n)[None, :]
    ky = fft.fftfreq(n, d=1/n)[:, None]
    q = kx**2 + ky**2
    invq = np.zeros_like(q)
    np.divide(1, q, out=invq, where=q>0)
    s = (4*np.pi/n)**2/24
    return kx,ky,q,invq,s,np.exp(-s*q)


def velocity_vorticity(wh):
    kx,ky,_,iq,_,_ = grid(wh.shape[-2])
    psi = wh*iq
    return np.stack((1j*ky*psi,-1j*kx*psi,wh))


def reference(omega,n):
    """Build truth on the fine grid without exposing it to the predictor."""
    fine = ft(omega)
    kx,ky,_,iq,_,_ = grid(omega.shape[0])
    psi = fine*iq
    uh = 1j*ky*psi
    uh[omega.shape[0]//2,:] = 0
    vh = -1j*kx*psi
    vh[:,-1] = 0
    u,v = inv(uh),inv(vh)
    g = grid(n)[-1]
    wbar = resize(fine,n)*g
    truth = -outer(inv(velocity_vorticity(wbar)))
    for j,(l,r) in enumerate(((u,u),(u,v),(v,v),(u,omega),(v,omega))):
        truth[j] += inv(resize(ft(l*r),n)*g)
    return wbar,truth


def derivatives(wh, order):
    """All order-r derivatives of the streamfunction in decreasing x order."""
    kx,ky,_,iq,_,_ = grid(wh.shape[0])
    psi = wh*iq
    return [inv(psi * ((1j*kx)**(order-j)) * ((1j*ky)**j))
            for j in range(order+1)]


def geometry(wh):
    xx,xy,yy = derivatives(wh,2)
    kx,ky,*_ = grid(wh.shape[0])
    return xy, yy-xx, inv(1j*kx*wh), inv(1j*ky*wh)


def transfers(tau,geom):
    a,b,wx,wy = geom
    return -(tau[0]-tau[2])*a-tau[1]*b, -(tau[3]*wx+tau[4]*wy)


def ngm(wh,m=3, *, project=False, return_series=False):
    """NGM2/4/6 from derivatives of one streamfunction.

    project=True computes Galerkin products on a 3/2 grid for sensitivity.
    """
    n = wh.shape[0]
    g2 = 2*grid(n)[4]
    if project:
        wh = resize(wh,3*n//2)
    a = derivatives(wh,2)
    tau = np.zeros((5,wh.shape[0],wh.shape[0]))
    result = []
    for r in range(1,m+1):
        b = derivatives(wh,r+2)
        for j in range(r+1):
            c = g2**r/(math.factorial(j)*math.factorial(r-j))
            u,v,w = a[j+1],-a[j],-(b[j]+b[j+2])
            tau[0] += c*(u*u)
            tau[1] += c*(u*v)
            tau[2] += c*(v*v)
            tau[3] += c*(u*w)
            tau[4] += c*(v*w)
        if return_series:
            result.append(inv(resize(ft(tau),n)) if project else tau.copy())
        a = b
    if return_series:
        return result
    return inv(resize(ft(tau),n)) if project else tau


def product(ah, n, padded):
    return resize(ft(outer(inv(resize(ah,padded)))),n)


def resolved(wh, *, project=False):
    """Exact product from the visible band alone, standard reconstruction."""
    n = wh.shape[0]
    g = grid(n)[-1]
    raw = velocity_vorticity(wh/g)
    ll = inv(g*product(raw,n,3*n//2))
    filtered = raw*g
    vv = inv(product(filtered,n,3*n//2)) if project else outer(inv(filtered))
    return ll-vv


def cc(x,y):
    x = x-x.mean()
    y = y-y.mean()
    denom = np.sqrt(np.mean(x*x)*np.mean(y*y))
    return np.mean(x*y)/denom if denom > 0 else np.nan


def score(tau,true,geom):
    pt,pz = transfers(tau,geom)
    rt,rz = transfers(true,geom)
    out = {}
    for field,a,b in (("pt",pt,rt), ("pz",pz,rz), ("t12",tau[1],true[1])):
        out[field+"_cc"] = cc(a,b)
        out[field+"_rel"] = np.sqrt(np.mean((a-b)**2)/np.mean(b*b))
        out[field+"_mean"] = a.mean()
        out[field+"_true"] = b.mean()
        out[field+"_rms"] = np.sqrt(np.mean(b*b))
    return out
