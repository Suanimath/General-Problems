"""Double-precision branch continuation and lab-frame integration from rest."""
from math import pi

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root

from waves import (P, R, PLUS, MINUS, FOUR, disk, gamma, midpoint_gamma, neg, q,
                   triads, xy)


def cartesian(v):
    return np.concatenate((v.real, v.imag))


def unpack(u):
    x, y = np.split(u, 2)
    return x+1j*y


def d_ngm(x, m):
    return np.exp(-x)*(1+x+x*x/2+(x**3/6 if m == 3 else 0))


class System:
    """One complex variable per conjugate pair. The two-wave forcing is sparse."""

    def __init__(self, model):
        self.model = model
        if model.startswith("Q"):
            self.keys = disk(int(model[1:]))
        elif model in ("low", "NGM4", "NGM6"):
            self.keys = disk(10)
        elif model in ("plus", "minus"):
            self.keys = (P, R, PLUS if model == "plus" else MINUS)
        else:
            assert model in ("A1", "G17", "static", "midpoint")
            self.keys = FOUR
        self.size = len(self.keys)
        assert self.keys[:2] == (P, R)
        self.decay = np.array([float(gamma(q(k))) for k in self.keys])
        self.n = np.array([k[1] for k in self.keys])
        ids = {k: i for i, k in enumerate(self.keys+tuple(map(neg, self.keys)))}
        scale, terms = triads(self.keys)
        rows = []
        for k, triplets in terms.items():
            for i, j, w in triplets:
                coef = w/scale
                if model.startswith("NGM"):
                    x = (q(i)+q(j)-q(k))/25
                    coef *= d_ngm(x, int(model[-1])//2)
                rows.append((ids[k], ids[i], ids[j], coef))
        self.out, self.i, self.j = (np.array([row[l] for row in rows], dtype=int)
                                    for l in range(3))
        self.weight = np.array([row[3] for row in rows])
        self.src = np.concatenate([self.i, self.j])
        self.dst = np.tile(self.out, 2)
        self.other = np.concatenate([self.j, self.i])
        self.jweight = np.tile(self.weight, 2)

    def nonlinear(self, u):
        if self.model == "A1":
            p, r, s, t = u
            return np.array([21/130*s*r.conjugate()-49/170*t*r,
                             -56/65*s*p.conjugate()+84/85*t.conjugate()*p,
                             .7*p*r, -.7*p*r.conjugate()])
        v = np.concatenate((u, u.conj()))
        products = self.weight*v[self.i]*v[self.j]
        return (np.bincount(self.out, weights=products.real, minlength=self.size)
                + 1j*np.bincount(self.out, weights=products.imag, minlength=self.size))

    def jac(self, u):
        v = np.concatenate((u, u.conj()))
        mat = np.zeros((self.size, 2*self.size), dtype=np.complex128)
        np.add.at(mat, (self.dst, self.src), self.jweight*v[self.other])
        a, b = np.hsplit(mat, 2)
        return np.hstack([a+b, 1j*(a-b)])

    def linear(self, omega):
        d = self.decay + 1j*omega*self.n
        if self.model == "static":
            d[2:] = self.decay[2:]
        elif self.model == "midpoint":
            d[2:] = float(midpoint_gamma())
        return d

    def branch(self, eps, omega, guess=None):
        d = self.linear(omega)
        force = np.zeros(self.size, complex)
        force[:2] = eps*d[:2]

        def residual(x):
            u = unpack(x)
            return cartesian(u-(force+self.nonlinear(u))/d)

        def jacobian(x):
            j = self.jac(unpack(x))/d[:, None]
            return np.eye(2*self.size)-np.vstack((j.real, j.imag))

        x0 = force/d if guess is None else guess
        res = root(residual, cartesian(x0), jac=jacobian, method="hybr",
                   options={"xtol": 1.e-12, "maxfev": 500})
        u = unpack(res.x)
        norm = float(np.max(np.abs(d*u-force-self.nonlinear(u))))
        before = norm
        # Keep status and residual of MINPACK even if Newton polishing helps.
        steps = 0
        for _ in range(2):
            if not np.isfinite(norm) or norm > 1e-7:
                break
            x = cartesian(u)
            trial = unpack(x-np.linalg.solve(jacobian(x), residual(x)))
            norm1 = float(np.max(np.abs(d*trial-force-self.nonlinear(trial))))
            if norm1 >= norm:
                break
            u, norm = trial, norm1
            steps += 1
        ok = np.isfinite(norm) and norm <= 5e-12
        if ok and self.model not in ("static", "midpoint"):
            j = self.jac(u)
            diag = np.diag(d)
            j -= np.hstack([diag, 1j*diag])
            eig = np.linalg.eigvals(np.vstack((j.real, j.imag)))
            growth = float(eig.real.max())
        else:
            growth = ""
        return u, dict(status=res.status, calls=res.nfev, accepted=int(ok),
                       raw_residual=before, polish=steps, residual=norm, growth=growth)

    def integrate(self, eps, omega, tol, end=84., samples=128):
        """Lab-frame adaptive solve, from zero, over 46.2 slow damping times."""
        assert self.model not in ("static", "midpoint")
        force = eps*self.linear(omega)[:2]

        def rhs(t, u):
            v = self.nonlinear(u)-self.decay*u
            v[0] += force[0]
            v[1] += force[1]*np.exp(1j*omega*t)
            return v

        duration = 2*pi/abs(omega) if omega else 2*pi
        times = np.linspace(end-duration, end, samples+1)
        result = solve_ivp(rhs, (0., end), np.zeros(self.size, complex),
                           t_eval=times, rtol=tol, atol=tol*eps*1e-3,
                           method="DOP853")
        if not result.success:
            raise RuntimeError(result.message)
        u = result.y*np.exp(-1j*omega*self.n[:, None]*times[None, :])
        return u, result.nfev


def physical_rhs(keys, u, side):
    """Independent real-space FFT check of the unfiltered convection sign.

    side > 3 sqrt(Q) excludes quadratic aliasing onto retained modes.
    """
    assert side > 3*np.sqrt(max(map(q, keys)))
    spectrum = np.zeros((side, side), complex)
    for k, z in zip(keys, u):
        x, y = xy(k)
        spectrum[x, y] = z
        spectrum[-x, -y] = np.conj(z)
    f = np.fft.fftfreq(side)*side
    a, b = np.meshgrid(f, f, indexing="ij")
    sq = a*a+b*b
    sq[0, 0] = 1

    def space(field):
        return np.fft.ifft2(field, norm="forward").real

    vx = space(1j*b*spectrum/sq)
    vy = space(-1j*a*spectrum/sq)
    wx = space(1j*a*spectrum)
    wy = space(1j*b*spectrum)
    raw = np.fft.fft2(-vx*wx-vy*wy, norm="forward")
    return np.array([raw[xy(k)] for k in keys])
