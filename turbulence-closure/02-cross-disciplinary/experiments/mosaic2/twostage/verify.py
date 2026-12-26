"""Small CPU tests. All inputs are generated in this file. Requires NumPy."""
import math
import numpy as np

from coefficients import FORMULAS
from certificate import bracket, deltas, old_half
from starter import THETA, floats as start_weights


class Affine:
    """Lawson step for w'=-D*w+F+B(t,w), constant diagonal D, constant F."""
    def __init__(self, name, h, D, F, B):
        p = FORMULAS[name].floats()
        self.a, self.b, self.d, self.r = [np.array(p[x]) for x in ("a", "b", "d", "r")]
        self.c, self.u = p["c"], p["u"]
        self.name, self.h, self.D, self.F, self.B = name, h, np.asarray(D), F, B
        self.calls = 0

    def E(self, dt):
        return np.exp(-self.D*(self.h*dt))

    def flow(self, dt, w):
        s = self.h*dt
        phi = np.divide(-np.expm1(-s*self.D), self.D,
                        out=np.full_like(self.D, s, dtype=float), where=self.D != 0)
        return self.E(dt)*w+phi*self.F

    def rhs(self, t, w):
        self.calls += 1
        return self.h*self.B(t*self.h, w)

    def history(self, V, delta, g, H):
        # Here g and H have already been transported to the end of the step.
        nxt = np.concatenate((V[1:], np.zeros_like(V[:1])), axis=0)
        return (self.E(1)*nxt + self.a[:, None]*delta
                + self.b[1:, None]*g + self.d[1:, None]*H)

    def step(self, n, w, V):
        g = self.rhs(n, w)
        e = self.u*g+self.r@V
        stage = self.flow(self.c, w+e)
        H = self.E(1-self.c)*self.rhs(n+self.c, stage)
        g = self.E(1)*g
        delta = self.E(1)*V[0]+self.b[0]*g+self.d[0]*H
        return self.flow(1, w)+delta, self.history(V, delta, g, H), stage

    def boot(self, w):
        q = float(THETA)
        k = [self.rhs(0, w)]
        aux = self.rhs(q/2, self.flow(q/2, w+q*k[0]/2))
        y1 = self.flow(q, w)+q*self.E(q/2)*aux
        k.append(self.rhs(q, y1))
        y2 = self.flow(2*q, w)+q*(self.E(2*q)*k[0]-2*self.E(1.5*q)*aux
                                 +3*self.E(q)*k[1])
        k.append(self.rhs(2*q, y2))
        for i in range(2, 6):
            y1, y2 = y2, self.flow(2*q, y1)+2*q*self.E(q)*k[i]
            k.append(self.rhs((i+1)*q, y2))
        aligned = np.stack([self.E(4-j*q)*v for j, v in enumerate(k)])
        pack = np.array(start_weights(self.name))@aligned
        return self.flow(4, w)+pack[0], pack[1:]

    def rk4(self, n, w, V, stride=1):
        """Four calls per block of stride steps. stride=2 is a stress control."""
        m = float(stride)
        k1 = self.rhs(n, w)
        k2 = self.rhs(n+m/2, self.flow(m/2, w+m*k1/2))
        k3 = self.rhs(n+m/2, self.flow(m/2, w)+m*k2/2)
        k4 = self.rhs(n+m, self.flow(m, w)+m*self.E(m/2)*k3)
        J1, J23, J4 = self.E(m)*k1, self.E(m/2)*(k2+k3), k4

        def derivative(x):
            return (1-3*x+2*x*x)*J1+(2*x-2*x*x)*J23+(-x+2*x*x)*J4

        def dense(x):
            return m*x*((1-1.5*x+2*x*x/3)*J1+(x-2*x*x/3)*J23+(-x/2+2*x*x/3)*J4)

        # For stride=2, keep the newly introduced registers in block-end units
        # until the entire block is complete. No inverse exponentials needed.
        V = self.E(m)*V
        for i in range(stride):
            g, H = derivative(i/m), derivative((i+self.c)/m)
            delta = dense((i+1)/m)-dense(i/m)
            V = (np.vstack([V[1:], np.zeros_like(V[:1])])+self.a[:, None]*delta
                 +self.b[1:, None]*g+self.d[1:, None]*H)
        return self.flow(m, w)+dense(1.), V

    def start(self, w0, method):
        if method == "eight":
            return self.boot(w0)
        w = w0.copy()
        V = np.zeros((4, len(w0)), dtype=w0.dtype)
        stride = {"rk4": 1, "paired": 2}[method]
        for i in range(0, 4, stride):
            w, V = self.rk4(i, w, V, stride)
        return w, V


def true(t):
    return np.array([np.sin(1.1*t)+0.25*np.cos(0.7*t),
                     0.7*np.cos(1.7*t)+0.2, 0.2*np.exp(-t)+np.sin(0.5*t)])


def derivative(t):
    return np.array([1.1*np.cos(1.1*t)-0.175*np.sin(0.7*t),
                     -1.19*np.sin(1.7*t), -0.2*np.exp(-t)+0.5*np.cos(0.5*t)])


def nonlinear(t, w):
    x, y, z = w
    return np.array([0.18*y*z + np.cos(t)*y/5,
                     -0.28*z*x+0.17*np.sin(x), 0.4*x*y-0.16*z*z])


D = np.array([0., 0.375, 1.3])
F = np.array([0.25, -0.3, 0.9])


def manufactured(t, w):
    ref = true(t)
    return derivative(t)+D*ref-F+nonlinear(t, w)-nonlinear(t, ref)


def convergence(name, boot):
    vals = []
    T = 2.0
    for n in (16, 32, 64, 128, 256):
        step = Affine(name, T/n, D, F, manufactured)
        w, V = step.start(true(0), boot)
        peak = np.linalg.norm(w-true(4*T/n), ord=np.inf)
        for j in range(4, n):
            w, V, _ = step.step(j, w, V)
            peak = max(peak, np.linalg.norm(w-true((j+1)*T/n), ord=np.inf))
        assert step.calls == 2*n+(8 if boot == "rk4" else 0)
        vals.append(peak)
    orders = np.log2(np.array(vals[:-1])/np.array(vals[1:]))
    print(f"{name:5s} {boot:6s} max at n>=4: " + " ".join(f"{x:.4e}" for x in vals)
          + "  order " + " ".join(f"{x:.3f}" for x in orders))
    assert abs(orders[-1]-4) < 0.25


def split_bias(name):
    """Two distinct RHS at the two stages have only a first-order guarantee."""
    p = FORMULAS[name].floats()
    a, b, d, r = [np.array(p[x]) for x in ("a", "b", "d", "r")]
    shift = float(FORMULAS[name].check()["shift"])
    vals = []
    for n in (64, 128, 256, 512, 1024):
        h, y = 1/n, 0.
        V = h*np.cumsum((b[1:]-d[1:])[::-1])[::-1]
        for i in range(n):
            g = h
            H = h*(-1+y+p["u"]*g+r@V)
            delta = V[0]+b[0]*g+d[0]*H
            if not i:
                assert abs(delta-2*d[0]*shift*h*h) < 1.e-13
            V = a*delta+b[1:]*g+d[1:]*H+np.r_[V[1:], 0.]
            y += delta
        vals.append(y)
    limit = 2*shift*math.expm1(0.5)
    order = np.log2(vals[-2]/vals[-1])
    print(f"{name:5s} split bias: p={order:.4f}, y(1)/h={1024*vals[-1]:.6f}, limit={limit:.6f}")
    assert abs(order-1) < .025


def roots(name, R):
    # Track the root from +1 by continuity. Linearized-state construction is
    # independent of the scalar elimination in coefficients.py.
    xs = [0., .25, .50, .75, 1., 1.25, 1.5, 1.6, 1.7]
    xs = [x for x in xs if x < R]+[R]
    nu = np.unique(np.r_[np.linspace(0., R, 3001), xs])
    z = 1j*nu
    if name in FORMULAS:
        f = FORMULAS[name]
        st = Affine(name, 1., 0., 0., lambda t, w: 1j*w)
        I = np.eye(5)
        a, b, d = st.a, st.b, st.d
        K = z[:, None]*I[0]
        stage = I[0]+st.u*K+st.r@I[1:]
        H = z[:, None]*stage
        delta = I[1]+b[0]*K+d[0]*H
        shift = np.vstack([I[2:], np.zeros(5)])
        reg = (shift+a[:, None]*delta[:, None, :]+b[1:, None]*K[:, None, :]
               +d[1:, None]*H[:, None, :])
        op = np.concatenate([(I[0]+delta)[:, None, :], reg], axis=1)
        A, L, M = np.array(f.scalar(), dtype=float)
        eig = np.linalg.eigvals(op)
        ev = eig[:, :, None]
        q = A+z[:, None]*L+z[:, None]**2*M
        resid = eig**5-np.sum(ev**np.arange(4, -1, -1)*q[:, None, :], axis=2)
        assert np.max(abs(resid)) < 5.e-12
    else:
        A, L, M = np.array(old_half(), dtype=float)
        op = np.zeros((len(z), 4, 4), complex)
        op[:, 0] = A+z[:, None]*L
        op[:, 1:, :-1] = np.eye(3)
        eig = np.linalg.eigvals(op)**2
    last, idx = 1., []
    for row in eig:
        j = abs(row-last).argmin()
        idx.append(j)
        last = row[j]
    idx = np.array(idx)
    primary = eig[np.arange(len(z)), idx]
    assert np.max(abs(np.diff(primary))) < .02
    parasitic = np.where(np.arange(eig.shape[1]) == idx[:, None], 0., abs(eig)).max(axis=1)
    print(name, "nu  |primary|  phase-nu(rad)  max|other|")
    for j in np.searchsorted(nu, xs):
        print(f"  {nu[j]:.6f}  {abs(primary[j]):.9f}  "
              f"{np.angle(primary[j])-nu[j]:+.9f}  {parasitic[j]:.9f}")


def transient(name, R):
    nu = np.linspace(0., R, 2001)
    for method in ("eight", "rk4", "paired"):
        st = Affine(name, 1., 0., 0., lambda t, w: 1j*nu*w)
        w, V = st.start(np.ones(len(nu), complex), method)
        y4 = abs(w).max()
        peak, stagepeak = y4, 0.
        for i in range(4, 84):
            w, V, stage = st.step(i, w, V)
            stagepeak = max(stagepeak, abs(stage).max())
            peak = max(peak, abs(w).max())
        print(f"{name:5s} {method:6s}  max|y4|={y4:.5f} "
              f"max|y4:84|={peak:.5f} max|stage|={stagepeak:.5f}")


def affine_crosscheck(name):
    # Independent global transform. Compare all registers as well as outputs.
    h = 0.043
    law = Affine(name, h, D, F, manufactured)

    def transformed(t, y):
        w = law.flow(t/h, y)
        return np.exp(D*t)*manufactured(t, w)

    plain = Affine(name, h, 0., 0., transformed)
    peak = 0.
    for mode in ("eight", "rk4", "paired"):
        y, U = plain.start(true(0), mode)
        w, V = law.start(true(0), mode)
        for n in range(4, 31):
            peak = max(peak, abs(law.flow(n, y)-w).max(), abs(law.E(n)*U-V).max())
            y, U, ys = plain.step(n, y, U)
            w, V, ws = law.step(n, w, V)
            peak = max(peak, abs(law.flow(n+law.c, ys)-ws).max())
    print(f"{name:5s} max difference under global IF transform {peak:.2e}")
    assert peak < 2.e-12


def main():
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    for name, f in FORMULAS.items():
        f.check()
        R = float(bracket(deltas(f.scalar()))[0])
        roots(name, R)
        transient(name, R)
        affine_crosscheck(name)
        for method in ("eight", "rk4", "paired"):
            convergence(name, method)
        split_bias(name)
    roots("wide4/2", float(bracket(deltas(old_half()))[0]))


if __name__ == "__main__":
    main()
