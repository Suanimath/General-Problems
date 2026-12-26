"""Reproducible synthetic checks. Run with python -B verify.py."""
from fractions import Fraction
from itertools import product
import numpy as np

from prior import (Square, carriers, carrier_rhs, corner, gain_from_averages, jh,
                   jfm_coefficient, lattice_coefficient)


def q(x):
    return x[0]**2+x[1]**2


def neg(x):
    return (-x[0], -x[1])


def jacobian_pair(x, y):
    """Both ordered terms of -u.grad(w), independent of coefficient tables."""
    def ordered(p, r):
        return Fraction(p[1]*r[0]-p[0]*r[1], q(p))
    return ordered(x, y)+ordered(y, x)


def sign_checks(grid):
    seen = set()
    rows = []
    n = grid.K-1
    for p in product(range(-n, n+1), repeat=2):
        for r in [(4, 0), (-4, 0), (0, 4), (0, -4)]:
            k = (p[0]+r[0], p[1]+r[1])
            if max(map(abs, k)) <= n:
                continue
            assert k not in seen
            seen.add(k)
            a = jacobian_pair(p, r)
            b = jacobian_pair(k, neg(r))
            e = jacobian_pair(k, neg(p))
            assert a+b+e == 0
            assert a/q(k)+b/q(p)+e/q(r) == 0
            assert a*b <= 0 <= a*e and q(r) < q(p) < q(k)
            if a:
                rows.append((p, r, k, float(a), float(b), float(e)))
    assert len(seen) == 1008 and len(rows) == 992
    print("selected, active, min/max active hidden q:", len(seen), len(rows),
          min(q(u[2]) for u in rows), max(q(u[2]) for u in rows))
    return rows


def sample(grid):
    rng = np.random.default_rng(120811)
    w = rng.normal(size=grid.q.shape)+1j*rng.normal(size=grid.q.shape)
    return .5*(w+w[::-1, ::-1].conj())*np.sqrt(grid.qi*np.exp(-grid.q/grid.K**2))


def location(grid, x):
    return tuple(i+grid.K-1 for i in x)


def sparse(grid, modes):
    w = np.zeros(grid.q.shape, complex)
    for x, s in modes.items():
        w[location(grid, x)] = s
        w[location(grid, neg(x))] = np.conj(s)
    return w


def half_tests(grid, w):
    """Repack as [y mod 2K, x>=0] with both Nyquist lines zero."""
    K = grid.K

    def pack(a):
        out = np.zeros((2*K, K+1), a.dtype)
        out[np.arange(1-K, K) % (2*K), :K] = a[K-1:, :].T
        return out

    multiplicity = np.ones(K+1)
    multiplicity[1:K] = 2.
    wh = pack(w)
    power = abs(wh)**2*multiplicity
    q = pack(grid.q)
    m0, m1, m2 = [np.sum(power*q**i) for i in range(3)]
    close((m0, m1, m2), grid.moments(w))
    ratio = .5/K**2
    gam = np.sum(power*q*(1-ratio*q))/np.sum(power*(1-ratio*q))
    close(wh*q*(gam-q)*np.sqrt(m2)/K**6, pack(jh(grid, w, ratio=ratio)))
    for pool in [False, True]:
        tabs = carriers(grid, pooled=pool)
        rhs = np.zeros_like(wh)
        for op in tabs:
            low = pack(op.low)
            m = power[low].sum()
            b = (power*pack(op.receiver)).sum()
            rhs += wh*(b*low-m*pack(op.donor))
        target = carrier_rhs(tabs, w)
        close(rhs, pack(target))
        d = -(wh.conj()*rhs).real*multiplicity
        close(((d*pack(grid.qi)).sum(), d.sum()), grid.losses(w, target))
    print("R2C [y,x] moments, carrier returns, losses and adaptive JH passed")


def finite_window(grid):
    """A decaying shear with exact zero Jacobian and forcing at k=4."""
    T = .75
    force_mode = (4, 0)
    at_force = 2./(grid.alpha+grid.nu*grid.f)
    d1 = grid.alpha+grid.nu
    dh = grid.alpha+grid.nu*grid.K**2
    w0 = sparse(grid, {force_mode:at_force, (1,0):1.})
    w1 = sparse(grid, {force_mode:at_force, (1,0):np.exp(-d1*T)})
    gp = (grid.budget(w1)[0]-grid.budget(w0)[0])/T
    gq = .25**2*(1-grid.f/grid.K**2)*np.expm1(-2*dh*T)/T
    # Exact mean losses for amplitudes 1 and 1/4 at k=1 and k=32.
    lp = -(1-grid.f)*np.expm1(-2*d1*T)/T
    lq = -.25**2*(1-grid.f/grid.K**2)*np.expm1(-2*dh*T)/T
    close(-lp-gp, 0.)
    close(-lp-gp-gq, lq)
    assert -lp > 0 and lq > 0
    print(f"exact shear, raw -mean L_P={-lp:.8g}, corrected={-lp-gp:.3g}, "
          f"mean L_Q={lq:.8g}")


def direct(grid, w, rows, memory):
    """Explicitly keep complex hidden amplitudes and contract each parent leg."""
    out = np.zeros_like(w)
    e_loss, z_loss = 0., 0.
    for p, r, k, a, b, e in rows:
        ip, ir = location(grid, p), location(grid, r)
        if memory == "unit":
            t = 1.
        elif memory == "static":
            t = 1./(grid.alpha+grid.nu*q(k))
        else:
            t = 1./sum(grid.alpha+grid.nu*q(x) for x in (p, r, k))
        z = a*t*w[ip]*w[ir]
        out[ip] += b*z*w[ir].conjugate()
        out[ir] += e*z*w[ip].conjugate()
        zz = abs(z)**2/t
        e_loss += zz/q(k)
        z_loss += zz
    return out, (e_loss, z_loss)


def close(a, b, atol=1.e-12):
    np.testing.assert_allclose(a, b, atol=atol, rtol=5.e-13)


def carrier_tests(grid, w, rows):
    for memory in ("unit", "static", "triad"):
        ref, loss = direct(grid, w, rows, memory)
        rhs = carrier_rhs(carriers(grid, memory=memory), w)
        close(rhs, ref)
        close(grid.losses(w, rhs), loss)
        close(rhs, rhs[::-1, ::-1].conj())
        pooled = carrier_rhs(carriers(grid, memory=memory, pooled=True), w)
        # Independent reconstruction for the pooled variant, including the
        # common scalar multiplier applied to the actual low modes.
        low = grid.q == grid.f
        equal = w.copy()
        equal[low] = np.sqrt(np.mean(abs(w[low])**2))
        raw, loss2 = direct(grid, equal, rows, memory)
        raw[low] = w[low]*np.mean(raw[low]/equal[low])
        close(pooled, raw)
        close(grid.losses(w, pooled), loss2)
        for e, z in [loss, loss2]:
            assert z > 0 and 1/2186 <= e/z <= 1/1025
        print(f"{memory:>6}  max direct error {abs(rhs-ref).max():.3e}  "
              f"unpooled E,Z={loss[0]:.8g},{loss[1]:.8g}  "
              f"pooled E,Z={loss2[0]:.8g},{loss2[1]:.8g}")

    table = carriers(grid, pooled=True)[0]
    assert (table.receiver >= 0).all() and (table.donor >= 0).all()
    x, y = grid.axes
    assert not np.any(table.donor[np.maximum(abs(x),abs(y)) < 28])
    assert not np.any(table.donor[x*y == 0])
    close(table.receiver, table.receiver.T)
    close(table.donor, table.donor.T)

    # D4 interchange and inversion of actual modal powers.
    out = carrier_rhs(carriers(grid), w)
    close(out.T, carrier_rhs(carriers(grid), w.T))
    close(out[::-1, :], carrier_rhs(carriers(grid), w[::-1, :]))
    # Same visible state, opposite hidden phases. Exact exchange can reverse.
    p, r, k, a, b, e = rows[130]
    u, v = 1.22-.51j, -.41+.117j
    for sign in (-1, 1):
        z = sign*a*u*v
        deriv = np.real([u.conjugate()*b*z*v.conjugate(),
                         v.conjugate()*e*z*u.conjugate(),
                         z.conjugate()*a*u*v])
        close(deriv.sum(), 0.)
        close(sum(d/q(mode) for d, mode in zip(deriv, (p, r, k))), 0.)
        close(deriv[-1], sign*abs(z)**2)
    rate = grid.alpha+grid.nu*q(k)
    errs = []
    for t in [.01, .005, .0025]:
        h = -np.expm1(-rate*t)/rate
        errs.append(abs(h-t))
    assert all(3.94 < x/y < 4.01 for x, y in zip(errs, errs[1:]))
    print("frozen source exact response minus t, absolute", *(f"{v:.6g}" for v in errs))


def budget_tests(grid, w):
    f = grid.f
    a = grid.K**2
    tau = .5/a
    m0, m1, m2 = grid.moments(w)
    e, z = grid.losses(w, corner(grid, w))
    assert z >= grid.K**2*e > 0
    g, ell = grid.budget(w)
    close(ell-2*(grid.alpha+f*grid.nu)*g,
          grid.nu*np.sum((grid.q-f)**2*grid.qi*abs(w)**2))
    cj = jfm_coefficient()
    lam = (cj*np.pi/grid.K)**6*np.sqrt(m2)
    for ratio in (None, 0., tau):
        rhs = jh(grid, w, cj=cj, ratio=ratio)
        e, z = grid.losses(w, rhs)
        if ratio is None:
            close((e, z), (.05*lam*m1, lam*(m2-.95*m1*m1/m0)))
        else:
            close(z, lam*(m0*m2-m1*m1)/(m0-ratio*m1))
            close(e, ratio*z)
            gamma = (m1-ratio*m2)/(m0-ratio*m1)
            assert 0 <= gamma*m0/m1 <= 1
        print(f"JH C={cj:.9g}, ratio={str(ratio):>14}  E,Z={e:.8g},{z:.8g}  "
              f"1024 E/Z={1024*e/z:.7g}")

    for s in (np.zeros_like(w), sparse(grid, {(4, 0): 1.}),
              sparse(grid, {(31, 31): 1.})):
        close(jh(grid, s, ratio=tau), 0.)
        close(carrier_rhs(carriers(grid), s), 0.)
    mono = sparse(grid, {(4, 0):1.})
    e, z = grid.losses(mono, jh(grid, mono))
    assert z > 0
    close(e/z, 1/16)
    print("monochromatic laminar example, ordinary JH 1024 E/Z =", 1024*e/z)

    # Purely algebraic, nonnegative unresolved dissipations, no NS trajectory.
    qh = np.array([1024, 1105, 2186, 4096, 8100])
    d = np.array([.3, 1.1, 2., .51, .08])
    re, rz = (d/qh).sum(), d.sum()
    b = rz-f*re
    assert b <= rz <= b/(1-f/a) and 0 <= re <= b/(a-f)
    close((1-16/1024)*64/63, 1.)
    # Nonzero endpoint contributions in an exact budget fixture.
    dee, dzz, dg = .003, -.01, .24
    phi_e, phi_z = re+dee, rz+dzz
    mean_l = -(phi_z-f*phi_e)-dg
    close(-mean_l-dg-(dzz-f*dee), b)
    assert not (-mean_l <= phi_z <= -mean_l*64/63)
    e, z = grid.losses(w, carrier_rhs(carriers(grid, pooled=True), w))
    c = gain_from_averages(mean_l, dg, e, z, f)
    close(c*(z-f*e), phi_z-f*phi_e)
    for pair in [(0., 0.), (1., .1)]:
        try:
            gain_from_averages(mean_l, dg, *pair)
        except ValueError:
            pass
        else:
            raise AssertionError("degenerate calibration accepted")
    print(f"stationary fixture B={b:.8g} Z={rz:.8g} upper={b*64/63:.8g}, "
          f"E={re:.8g} upper={b/1008:.8g}")
    print(f"finite fixture -mean L={-mean_l:.8g} actual Phi_Z={phi_z:.8g}")


def geometry_tests(grid):
    ref = jfm_coefficient()
    for disk in (True, False):
        for minimum in (1, 5):
            c, (m0, m1, m2) = lattice_coefficient(grid, disk=disk, minimum=minimum)
            mask = (grid.q >= minimum**2)
            if disk:
                mask &= grid.q < grid.K**2
            # Synthetic coefficients with proxy flux eta=1 and A=2.
            w = np.sqrt(2./np.pi*grid.qi)*mask
            close(grid.moments(w), (m0, m1, m2))
            e, z = grid.losses(w, jh(grid, w, cj=c))
            close(z, 1.)
            print(f"{'disk' if disk else 'square'} k>={minimum}  count={mask.sum()} "
                  f"C_JH={c:.10g}  lambda/JFM={(c/ref)**6:.10g}  E/Z={e/z:.7g}")
            if not disk and minimum == 5:
                d_f = grid.alpha+grid.nu*grid.f
                floor = (grid.alpha*m0+grid.nu*m1)*(grid.nu*m1)**2
                cap = 8./(4*d_f)
                assert floor > cap
                print(f"conditional 4 cos(4y) proxy conflict, "
                      f"minimum drain={floor:.8g} > upper={cap:.8g}")


def counterexamples(grid):
    # Missing important partners when the visible carrier ring is empty.
    p, r = (31,1), (1,2)
    w = sparse(grid, {p:1., r:1.})
    close(carrier_rhs(carriers(grid), w), 0.)
    a = jacobian_pair(p, r)
    assert a and max(abs(x+y) for x,y in zip(p,r)) >= grid.K
    print("omitted crossing (31,1)+(1,2), exact hidden tendency", a,
          "carrier contribution 0")
    # Pooling redistributes variance to an absent carrier direction.
    w = sparse(grid, {(31,1):1., (0,4):1.})
    close(carrier_rhs(carriers(grid), w), 0.)
    p = grid.losses(w, carrier_rhs(carriers(grid, pooled=True), w))
    assert p[1] > 0
    print(f"inactive x-direction example, separate/pooled Z=0/{p[1]:.8g}")
    # Instantaneously pinning the mean target destroys the dynamics of G.
    for mode in [(1,0), (6,1)]:
        g, loss = grid.budget(sparse(grid, {mode:1.}))
        close(-loss-max(-loss, 0.), -max(loss, 0.))
        print(f"instant clip {mode} G={g:.8g}, L={loss:.8g}, Gdot={-max(loss,0.):.8g}")


if __name__ == "__main__":
    grid = Square()
    w = sample(grid)
    rows = sign_checks(grid)
    half_tests(grid, w)
    finite_window(grid)
    carrier_tests(grid, w, rows)
    budget_tests(grid, w)
    geometry_tests(grid)
    counterexamples(grid)
    print("All synthetic checks passed.")
