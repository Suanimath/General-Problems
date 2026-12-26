"""CPU algebra check for clock mapping, RK4-started wide4 and a radial guard.

A short single segment. Inputs and outputs use the observation Gaussian.
The optional projection_ceiling parameter forces contractions ONLY in tests.
"""

import numpy as np
if __package__:
    from .strain import bracket, grid, validate
else:
    from strain import bracket, grid, validate


A = np.array([2336., -138., -1861., 1711.])/2048.
B = np.array([37303., -45603., 35925., -1057.])/16384.
C = np.array([A[0]-1., A[0]+A[1]-1., -A[3]])[:, None, None]


class Clock:
    def __init__(self, n, model, h, shift=0., cap=.14, nu=.001, force_axis="y"):
        x, y, q, iq, mult, g = grid(n)
        if n <= 8 or force_axis not in ("x", "y") or h <= 0 or cap < 0 or nu < 0:
            raise ValueError("bad integration parameters")
        self.model, self.h, self.nu = model, h, nu
        self.q, self.iq, self.mult, self.g = q, iq, mult, g
        self.d = np.broadcast_to(np.asarray(shift, float), q.shape)
        if np.any(self.d < -.05) or not np.isfinite(self.d).all():
            raise ValueError("apply floor to static shift before construction")
        self.r = r = ((1.+(q*(h/cap)**2)**8)**(-1./16.) if cap
                      else np.ones_like(q))
        L0 = r*(.1+nu*q)
        L = L0 + r*self.d
        self.rate = L
        self.force = np.zeros_like(q)
        if force_axis == "y":
            self.force[4, 0] = self.force[-4, 0] = -2.
        else:
            self.force[0, 4] = -2.
        self.ext = r*self.force/L
        self.E, self.R = np.exp(-h*L), np.exp(-h*L/2.)
        self.f = -np.expm1(-h*L)*self.ext
        decay = L0[mult > 0].min()
        self.fade = np.exp(-h*decay)
        load = np.sqrt(np.sum(mult*r*self.force**2))*(-np.expm1(-h*decay))/decay
        self.load = load*np.array([.25, 1.])

    def explicit(self, w):
        return self.r*(bracket(w) + self.model.rhs(w) + self.d*w)

    def norms2(self, w, weighted=True):
        p = self.mult*abs(w)**2
        if weighted:
            p /= self.r
        return np.array([(p*self.iq).sum(), p.sum()])

    def limit(self, old, trial):
        bounds = self.fade*np.sqrt(self.norms2(old))+self.load
        got = np.sqrt(self.norms2(trial))
        return min(1., *np.divide(bounds, got, out=np.ones_like(bounds), where=got > 0))

    def run(self, observed, steps, transposed=False, protect=True, projection_ceiling=None):
        validate(observed)
        if steps < 1 or projection_ceiling is not None and not 0 < projection_ceiling <= 1:
            raise ValueError("invalid trajectory")
        w = observed/self.g
        out, factors, history = [observed], [], []
        h, E, R, ext = self.h, self.E, self.R, self.ext
        V = np.zeros((3, *w.shape), dtype=np.complex128)
        for t in range(steps):
            k1 = self.explicit(w)
            if t < 3:
                k2 = self.explicit(R*(w-ext + .5*h*k1) + ext)
                k3 = self.explicit(R*(w-ext) + ext + .5*h*k2)
                k4 = self.explicit(E*(w-ext) + ext + h*R*k3)
                d = (h/6.)*(E*k1+2.*R*(k2+k3)+k4)
                trial = E*w + self.f + d
            elif transposed:
                d = E*(V[0] + h*B[0]*k1)
                trial = E*w + self.f + d
            else:
                trial = ext+sum(E**(j+1)*(A[j]*(state-ext)+h*B[j]*rhs)
                                for j, (state, rhs) in enumerate([(w,k1), *history]))
            if transposed:
                nxt = np.stack((V[1], V[2], np.zeros_like(w)))
                V = C*d + E*(nxt+h*B[1:, None, None]*k1)
            else:
                history = [(w, k1), *history[:2]]
            if not np.isfinite(trial).all() or np.max(abs(self.g*trial)) > 1.e4:
                raise ArithmeticError("unstable before radial contraction")
            c = self.limit(w, trial)
            if projection_ceiling is not None:
                c = min(c, projection_ceiling)
            factors.append(c)
            if protect and c < 1.:
                if transposed:
                    V += C*(c-1.)*trial
                trial = c*trial
            w = trial
            out.append(w*self.g)
        return np.array(out), np.array(factors)
