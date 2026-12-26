"""Proposed high-frequency completion. This module sees coarse omega only."""
import numpy as np
from solver import Grid, Products, truncate, inv, ft


class Ring:
    def __init__(self, g, p=1.5, lam=1/16, mu=.35, extra=True):
        self.g, self.p, self.lam, self.mu, self.extra = g, p, lam, mu, extra
        k = g.h
        assert k%16 == 0
        self.ext = Grid(2*(k+k//16), filtered=False, backend=g.backend)
        self.ext.pad = (3*g.n//2 + g.n//16)
        h = self.ext
        # A quadratic product from either input has support in |ki|<=2*(h.h-1).
        assert h.pad-2*(h.h-1) > k-1
        self.pe = Products(h)
        radius = np.sqrt(g.q)
        self.vfactor = (radius/k)**(p+1)
        self.riesz = 1j*np.stack(np.broadcast_arrays(g.x, g.y))*np.sqrt(g.iq)*(radius/k)**p
        self.ring = np.maximum(abs(h.x), abs(h.y)) >= k
        self.back = (1j*np.stack(np.broadcast_arrays(h.x, h.y)) * np.sqrt(h.iq)
                     * (k*np.sqrt(h.iq))**p*self.ring)
        self.fft = self.pe.fft

    def extension(self, w):
        if not self.extra:
            return np.zeros(self.ext.shape, complex)
        if self.fft:
            a = self.fft.derivatives(self.riesz, w)[:2]
        else:
            a = inv(truncate(self.riesz*w, self.ext.pad))
        norm2 = a[0]*a[0]+a[1]*a[1]
        scale = self.lam*norm2.mean()
        if scale <= 0:
            return np.zeros(self.ext.shape, complex)
        mask = scale/(norm2+scale)
        if self.fft:
            fb = np.stack([self.fft.forward(a[i]*mask, self.ext.n) for i in range(2)])
        else:
            fb = truncate(ft(a*mask), self.ext.n)
        return np.sum(self.back*fb, axis=0)/(mask*mask).mean()

    def total(self, filtered):
        raw = filtered/self.g.g
        h = truncate(raw, self.ext.n)+self.extension(raw)
        first, _ = self.pe.evaluate(h)
        if self.mu:
            v = truncate(raw*self.vfactor, self.ext.n)
            other, _ = self.pe.evaluate(v)
            first += self.mu*other
        return self.g.g*truncate(first, self.g.n)


class DynamicRing(Ring):
    """ring1. Both moment inequalities concern unfiltered visible coordinates."""
    def __init__(self, g, switches="111", fixed=None, regularized=False):
        super().__init__(g, extra=switches[0] == "1")
        self.use_mu = switches[1] == "1"
        self.constrain = switches[2] == "1"
        self.fixed = fixed
        self.regularized = regularized
        self.kappa = np.maximum(abs(g.x), abs(g.y))/g.h
        self.b6 = (self.kappa >= .75) & (self.kappa < .875)
        self.b7 = (self.kappa >= .875) & (self.kappa < 1)
        self.mweight = (g.q/g.h**2)**2.5
        self.rho = self.kappa**4
        self.rate = self.rho*g.q
        self.limit = 4*g.h**2
        self.steps = self.triggers = self.caps = 0
        self.max_excess = 0.
        self.last = {}

    def coefficient(self, mag):
        e = mag*self.g.iq
        b6, b7 = e[self.b6].sum(), e[self.b7].sum()
        m = (e*self.mweight).sum()
        if not (m > 0 and b7 > 0):
            return 0.
        if self.regularized:
            return min(.75, 1.75*(b7/m)**2/max((b6-b7)/m, 1/64))
        if b6 <= b7:
            return .75
        return min(.75, 1.75*b7*b7/((b6-b7)*m))

    def correction(self, raw, mag, r):
        g, limit = self.g, self.limit
        energy, enstrophy = g.dot(raw*g.iq, r), g.dot(raw, r)
        a, b = (self.rho*mag).sum(), (self.rate*mag).sum()
        if b > 0:
            nu = max(0., enstrophy/b, (limit*energy-enstrophy)/(limit*a-b))
        else:
            nu = 0.
        value = r-nu*self.rate*raw
        ep, zp = g.dot(raw*g.iq, value), g.dot(raw, value)
        self.last = dict(mu=self.mu, nu=nu, input_E=energy, input_Z=enstrophy,
                         output_E=ep, output_Z=zp, slack=zp-limit*ep)
        self.max_excess = max(self.max_excess, zp, ep-zp/limit)
        self.steps += 1
        self.triggers += int(nu > 0)
        self.caps += int(self.mu == .75)
        return value

    def total(self, filtered):
        raw = filtered/self.g.g
        mag = self.g.sqweights*np.abs(raw)**2
        self.mu = self.coefficient(mag) if self.use_mu else 0.
        if self.fixed is not None:
            self.mu = self.fixed
        z = 1.5*self.extension(raw)
        first, _ = self.pe.evaluate(truncate(raw, self.ext.n)+z)
        if self.mu:
            v = truncate(raw*self.vfactor, self.ext.n)
            first += self.mu*self.pe.evaluate(v)[0]
        total = truncate(first, self.g.n)
        if self.constrain:
            total = self.correction(raw, mag, total)
        return self.g.g*total
