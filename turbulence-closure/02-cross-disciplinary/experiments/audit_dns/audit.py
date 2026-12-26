"""Independent complex-velocity implementation of Gaussian FDNS and gradient stresses."""
from dataclasses import dataclass
from functools import cached_property
from math import comb, factorial

import numpy as np
from scipy import fft


def fwd(a, disposable=False):
    return fft.fft2(a, norm="forward", overwrite_x=disposable, workers=1)


def inv(a, disposable=False):
    return fft.ifft2(a, norm="forward", overwrite_x=disposable, workers=1)


def wave(n):
    assert n % 2 == 0
    return fft.fftfreq(n, 1/n)


def crop(hat, n):
    """Keep integer coefficients with both components strictly below n/2 in magnitude."""
    N = hat.shape[0]
    assert hat.shape == (N, N) and n < N
    h = n // 2
    out = np.zeros((n, n), dtype=np.complex128)
    for a in (slice(0, h), slice(1-h, None)):
        for b in (slice(0, h), slice(1-h, None)):
            out[a, b] = hat[a, b]
    return out


def complex_velocity(wh):
    """U = u+iv, (u,v) = (psi_y, -psi_x). Nyquist first derivatives vanish."""
    k = wave(len(wh))
    q = k[None, :]**2 + k[:, None]**2
    q[0, 0] = np.inf
    k[len(k)//2] = 0
    mult = k[None, :] + 1j*k[:, None]
    mult /= q
    mult *= wh
    return mult


@dataclass
class Stress:
    T: np.ndarray  # tau11 - tau22 + 2i tau12
    Z: np.ndarray  # sigma_x + i sigma_y


@dataclass
class Filtered:
    wh: np.ndarray

    @cached_property
    def n(self):
        return len(self.wh)

    @cached_property
    def delta(self):
        return 4*np.pi/self.n

    @cached_property
    def uh(self):
        return complex_velocity(self.wh)

    @cached_property
    def u(self):
        return inv(self.uh)

    @cached_property
    def w(self):
        return inv(self.wh).real

    @cached_property
    def ik(self):
        k = wave(self.n)
        return 1j*(k[None, :] + 1j*k[:, None])

    @cached_property
    def shear(self):
        return inv(self.ik*self.uh, True)

    @cached_property
    def grad_w(self):
        return inv(self.ik*self.wh, True)

    @cached_property
    def lap_shear(self):
        return inv(self.ik**2*self.wh*(-1j), True)

    def powers(self, stress):
        P = -0.5*(stress.T.conj()*self.shear).real
        Z = -(stress.Z.conj()*self.grad_w).real
        curl = -0.5*(stress.T.conj()*self.lap_shear).real
        return P, Z, curl


def labelled(omega, n):
    """Compute spectral cutoffs of DNS products on the original grid before subsampling."""
    k = wave(n)
    g = np.exp(-(k[:, None]**2 + k[None, :]**2)*(4*np.pi/n)**2/24)
    wh = fwd(omega)
    resolved = Filtered(g*crop(wh, n))
    uh = complex_velocity(wh)
    del wh
    U = inv(uh, True)
    del uh

    def restrict(product):
        return inv(g*crop(fwd(product, True), n), True)

    stress = Stress(restrict(U*U)-resolved.u**2, restrict(U*omega)-resolved.u*resolved.w)
    return resolved, stress


def gradient_models(resolved, top=3):
    """Symmetric Cartesian derivatives grouped by the number of x derivatives."""
    ik = wave(resolved.n)*1j
    T = np.zeros_like(resolved.wh)
    Z = np.zeros_like(T)
    for j in range(1, top+1):
        for x in range(j+1):
            op = (ik[None, :]**x)*(ik[:, None]**(j-x))
            du = inv(op*resolved.uh, True)
            dw = inv(op*resolved.wh, True).real
            weight = comb(j, x)*(resolved.delta**2/12)**j/factorial(j)
            T += weight*du*du
            Z += weight*du*dw
        yield f"NGM{2*j}", Stress(T.copy(), Z.copy())


def pearson(a, b):
    u, v = a-a.mean(), b-b.mean()
    norm = np.sqrt(np.sum(u*u)*np.sum(v*v))
    return float(np.sum(u*v)/norm) if norm else np.nan


def score(resolved, truth, additional=None):
    """Never pass DNS, FDNS stress or scores as arguments to closures."""
    p0, z0, c0 = resolved.powers(truth)
    # Additional closures only receive the filtered field, not the unfiltered labels.
    models = [("FDNS", truth), *gradient_models(resolved)]
    if additional is not None:
        models.extend(additional(resolved))
    for name, stress in models:
        p, z, c = resolved.powers(stress)
        row = dict(model=name, n=resolved.n, cc_P=pearson(p, p0), cc_Z=pearson(z, z0),
                   cc_tau12=pearson(stress.T.imag, truth.T.imag),
                   P=p.mean(), Z=z.mean(), Zcurl=c.mean(),
                   P_ref=p0.mean(), Z_ref=z0.mean(), Zcurl_ref=c0.mean(),
                   ratio_P=p.mean()/p0.mean(), ratio_Z=z.mean()/z0.mean(),
                   ratio_Zcurl=c.mean()/c0.mean(),
                   rel_P=np.sqrt(np.mean((p-p0)**2)/np.mean(p0**2)),
                   rel_Z=np.sqrt(np.mean((z-z0)**2)/np.mean(z0**2)))
        if name == "NGM2":
            # Incompressibility cancels its local P exactly; no Pearson for a zero field.
            if np.max(np.abs(p)) > 1e-11*np.max(np.abs(p0)):
                raise ArithmeticError("NGM2 energy cancellation failed")
            row["cc_P"] = np.nan
        yield row
