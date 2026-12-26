"""Extra theory checks for time-dependent hidden-shell transport.

The only real inputs consumed here are the permitted visible development
moment tables via audit.archive("visible"). Dynamics tests use synthetic paths.
"""
from fractions import Fraction
import math
import numpy as np
from scipy.linalg import eigh_tridiagonal, solve_banded
from scipy.integrate import solve_ivp

from audit import ALPHA, NU, SIZES, archive, calibrate, shape, write_csv


def exterior(K, D, c, nu, last):
    js = np.arange(K, last+1, dtype=float)
    cap = js/2
    g = -2*D/np.diff(1/np.arange(K-1, last+2, dtype=float)**2)
    load = js*(ALPHA+nu*c*js**2)
    # Tridiagonal A with ground at last+1. C is diag(js/2).
    A = np.zeros((3, len(js)))
    A[0,1:] = -g[1:-1]
    A[2,:-1] = A[0,1:]
    A[1] = load+g[1:]+g[:-1]
    drive = np.zeros(len(js))
    drive[0] = g[0]
    return g[0], A, drive, cap


def moments(g, A, drive, cap):
    phi = solve_banded((1,1), A, drive)
    h0 = g-drive@phi
    p = cap*phi
    h1 = p@phi
    h2 = p@solve_banded((1,1), A, p)
    return phi, h0, h1, h2


def transfer(A, drive, cap, g, s):
    system = A.astype(complex)
    system[1] += s*cap
    return g-drive@solve_banded((1,1), system, drive)


def pole(Y, C, tau, s):
    return Y+C*s/(1+tau*s)


def deriv_rational(K, D, c, nu, last):
    """Check the derivative identity without using a finite difference."""
    Y = 0.
    C = 0.
    M = 0.
    # Use load(last+1) -> infinity as a Dirichlet ground.
    for left in range(last,K-2,-1):
        right = left+1
        g = 2*D/(left**-2-right**-2)
        if left == last:
            Y = g
            continue
        a = Y+right*(ALPHA+nu*c*right**2)
        b = C+right/2
        r = g/(g+a)
        Y, C, M = (a*r, b*r**2, r**2*(M+b*b/(g+a)))
    return Y,C,M


def certificate():
    """Exact energy and enstrophy fluxes for arbitrary nonsteady inputs."""
    D = Fraction(7,31)
    c = Fraction(6,5)
    potentials = [Fraction(11,14), Fraction(4,7), Fraction(2,3), Fraction(6,7)]
    f, h = [], []
    for j, (x,y) in enumerate(zip(potentials, potentials[1:]), 12):
        b0, b1 = 1/(c*j*j), 1/(c*(j+1)**2)
        flux = 2*D/c/(b0-b1)*(x-y)
        heat = b0*flux-2*D*x/c
        assert heat == b1*flux-2*D*y/c
        f.append(flux)
        h.append(heat)
    for n in (1,2):
        assert h[n-1]-h[n] == (f[n-1]-f[n])/(c*(12+n)**2)
    # A geometric lattice gives the established directional splitting ratio.
    for s in [Fraction(2), Fraction(3,2), Fraction(6,5)]:
        u = (s*s-1)/(s*s-s**-2)
        assert u == s*s/(1+s*s)
        assert u/s**2 == 1/(1+s*s)


def hidden_ambiguity(K):
    """Two arbitrary real hidden amplitudes span both instantaneous fluxes."""
    r, p, t = (4,0), (K-1,1), (K-2,2)
    k, l = (K+3,1), (K+2,2)
    q = lambda z: z[0]**2+z[1]**2
    def exact(a, b):
        w = {r:1, p:1, t:1, k:a, l:b}
        w.update({(-x,-y):v for (x,y),v in w.items()})
        z, e = Fraction(0), Fraction(0)
        for i,m in w.items():
            for j,n in w.items():
                out = (i[0]+j[0], i[1]+j[1])
                if out in w and max(map(abs,out))<K:
                    dot = Fraction(i[1]*j[0]-i[0]*j[1], q(i))*m*n*w[out]
                    z -= dot
                    e -= dot/q(out)
        return z,e
    z1,e1 = exact(1,0)
    z2,e2 = exact(0,1)
    assert z1/q(k)==e1 and z2/q(l)==e2 and z1*e2-z2*e1!=0
    assert exact(2,-3)==(2*z1-3*z2,2*e1-3*e2)
    assert exact(0,0)==(0,0)
    print(f"K={K}, hidden Jacobian 2x2 determinant {float(z1*e2-z2*e1):.7g}")


def synthetic_window():
    K, D, c, nu, n = 8, .18, 1.28, .001, 34
    g,A,b,C = exterior(K,D,c,nu,n)
    phi,Y,first,second = moments(g,A,b,C)
    h = K-1
    bh = 1/(c*h*h)
    t_final = .36
    A0 = np.diag(A[1])+np.diag(A[0,1:],1)+np.diag(A[2,:-1],-1)
    lambdas, o = eigh_tridiagonal(A[1]/C,A[0,1:]/np.sqrt(C[1:]*C[:-1]))
    weights = ((b/np.sqrt(C))@o)**2/lambdas
    tt = 1/lambdas
    assert np.all(weights>=0)
    assert lambdas.min() > 2*(ALPHA+nu*c*K**2)
    np.testing.assert_allclose([weights.sum(), weights@tt, weights@tt**2],
                               [g-Y, first, second], rtol=1.e-12)
    tau_fast, tau_slow = first/(g-Y), second/first
    third = weights@tt**3
    assert tau_fast <= tau_slow <= tt.max()
    for s in list(np.logspace(-4,5,31))+list(1j*np.logspace(-4,5,31)):
        ex = transfer(A,b,C,g,s)
        rec = Y+weights@(s*tt/(1+s*tt))
        np.testing.assert_allclose(ex, rec, atol=1.e-11)
        hi, lo = pole(Y,first,tau_fast,s), pole(Y,first,tau_slow,s)
        if s.imag == 0:
            assert lo <= ex.real+1.e-10 and ex.real <= hi+1.e-10
        assert abs(ex-Y-first*s)<=second*abs(s)**2+1.e-10
        assert abs(ex-hi) <= abs(s)**2*(second-first*tau_fast)+1.e-10
        assert abs(ex-lo) <= abs(s)**3*(third-first*tau_slow**2)+1.e-10
    # The time-dependent input is not a prescribed steady state. The last three
    # auxiliary variables integrate u_h, F_Z and F_E independently.
    u = lambda t: .45+2*t+1.2*math.sin(t*19)**2
    def rhs(t, total):
        z = total[:-3]
        du = (b*u(t)-A0@z)/C
        flux = g*(u(t)-z[0])
        heat = flux/(c*K*K)-2*D*z[0]/c
        return np.r_[du,u(t),flux,heat]
    init = np.r_[1.7*phi, 0., 0., 0.]
    sol = solve_ivp(rhs, [0., t_final], init, method="DOP853", rtol=3.e-12,atol=1.e-14)
    assert sol.success
    u_bar, flux, heat = sol.y[-3:,-1]/t_final
    lag = (C*phi)@(sol.y[:-3,-1]-init[:-3])/t_final
    np.testing.assert_allclose([flux,heat],[Y*u_bar+lag,bh*flux-2*D*u_bar/c],
                               rtol=1.e-11, atol=1.e-12)
    print(f"synthetic window: u_bar={u_bar:.8g} exact F={flux:.8g} "
          f"static F={Y*u_bar:.8g} weighted endpoint={lag:.8g} "
          f"reconstruction error={abs(flux-Y*u_bar-lag):.3g}")
    # Same currently observed boundary, different positive hidden states.
    assert g*(1-.2) > 0 > g*(1-1.2)


def radial(w, rhs, mu, eps):
    """Smooth radial RHS action preserving the phase component."""
    if eps <= 0:
        raise ValueError("A positive regularizer is required")
    return rhs-mu*np.real(w.conj()*rhs)*w/((1+mu)*abs(w)**2+eps)


def split_memory(w, r, mu, tau, dt):
    """Exact isolated mode-power exchange. Freeze the singular m=0 case."""
    m = abs(w)**2
    if min(float(r.min()), float(mu.min()),dt) < 0 or tau <= 0:
        raise ValueError("Expected nonnegative masses and a positive timescale.")
    arg = np.where(m == 0., 0., -(1+mu)*dt/tau)
    s, decay = -np.expm1(arg), np.exp(arg)
    a, b = mu/(1+mu), 1/(1+mu)
    # Avoid cancellation when 1-mu*z or 1-z is close to zero.
    mm = (b+a*decay)*m+(a*s)*r
    rr = (b*s)*m+(a+b*decay)*r
    rr = np.where(m == 0., r, rr)
    phase = np.divide(w, abs(w), where=m>0, out=np.zeros_like(w))
    return np.sqrt(mm)*phase, rr


def response_tests():
    rng = np.random.default_rng(2731)
    w = rng.normal(size=160)+1j*rng.normal(size=160)
    rhs = rng.normal(size=160)+1j*rng.normal(size=160)
    mu = np.exp(rng.normal(size=160))
    w[0] = 0.
    eps = 1.e-5
    r = radial(w, rhs, mu, eps)
    np.testing.assert_allclose((w.conj()*r).imag, (w.conj()*rhs).imag,
                               atol=1.e-14, rtol=1.e-13)
    grad = 1+mu*abs(w)**2/(abs(w)**2+eps)
    np.testing.assert_allclose(grad*(w.conj()*r).real, (w.conj()*rhs).real,
                               atol=1.e-14, rtol=1.e-13)
    # The limit at zero of the unregularized rule depends on the path.
    real_lim = 1/(1+mu[0])
    imag_lim = 1.
    assert real_lim != imag_lim
    r = rng.random(len(w))
    for dt in (1.e-5, .03, 1., 100.):
        y,s = split_memory(w,r,mu,.06,dt)
        np.testing.assert_allclose(abs(y)**2+mu*s, abs(w)**2+mu*r,
                                   atol=1.e-14,rtol=1.e-13)
        assert np.all(s >= 0)
        np.testing.assert_allclose((w.conj()*y).imag, 0., atol=1.e-14)
        assert y[0] == 0 and s[0] == r[0]
    print("instantaneous radial correction and isolated memory exchange passed")


def development():
    tables, examples = [], []
    with archive("visible") as visible:
        for src,nu in NU.items():
            for n in SIZES:
                K = n//2
                key = f"{src}_{n}_"
                p = visible[key+"power"].mean(axis=0)
                a = visible[key+"action"].mean(axis=0)
                D,c,_,weights = calibrate(p,a)
                net, base, _ = shape(p,weights,c,nu,D)
                g,A,b,cm = exterior(K,D,c,nu,net.terminal)
                phi,Y,C,M = moments(g,A,b,cm)
                rec = deriv_rational(K,D,c,nu,net.terminal)
                np.testing.assert_allclose([Y,C,M],rec,rtol=5.e-12,atol=5.e-12)
                farther = moments(*exterior(K,D,c,nu,(3*net.terminal)//2))[1:]
                np.testing.assert_allclose([Y,C,M],farther,rtol=5.e-12,atol=0.)
                np.testing.assert_allclose(Y,net.y,rtol=5.e-12)
                fast,slow = C/(g-Y), M/C
                assert 0 < fast <= slow < 1/(2*(ALPHA+nu*c*K**2))
                # D and theta identifiability with fixed weights.
                previous, turn, old_v = 0., np.inf, np.zeros(K)
                for t in D*2.**np.arange(-3,4):
                    u,diag,z = shape(p,weights,c,nu,t)
                    assert u.theta < turn and (u.velocity>=old_v-1.e-11).all()
                    assert z*(1-16*u.theta) > previous
                    previous, turn, old_v = z*(1-16*u.theta), u.theta, u.velocity
                tables.append(dict(src=src,n=n,Y=Y,C=C,M2=M,tau_fast=fast,tau_slow=slow,
                                   gamma_last_only=1/(1+2*C/(K-1)),
                                   gamma_min=(1/(1+2*C*base/Y)).min()))
                # Probe angular frequencies, not sampled flow spectra.
                for omega in (1.,10.,100.):
                    s = 1j*omega
                    y = transfer(A,b,cm,g,s)
                    af = pole(Y,C,fast,s)
                    al = pole(Y,C,slow,s)
                    examples.append(dict(src=src,n=n,omega=omega,real=y.real,imag=y.imag,
                                         static=abs(Y/y-1),lead=abs((Y+C*s)/y-1),
                                         fast=abs(af/y-1),slow=abs(al/y-1)))
    write_csv("storage.csv",tables)
    write_csv("response.csv",examples)


if __name__ == "__main__":
    certificate()
    hidden_ambiguity(32)
    hidden_ambiguity(64)
    synthetic_window()
    response_tests()
    development()
