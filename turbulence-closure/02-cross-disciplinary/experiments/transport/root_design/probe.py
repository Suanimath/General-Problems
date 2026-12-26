"""CPU scalar checks. Neither a flow solver nor a hardware timing test."""

import json
import platform
import numpy as np
import scipy
from scipy.optimize import brentq
from schemes import SCHEMES


def matrix(method, y):
    """One-step matrix of [w,V1,...] for lambda*h=i*y, D=F=0."""
    _, B, C = method.arrays()
    n = method.steps
    y = np.atleast_1d(y)
    m = np.zeros((len(y), n, n), dtype=complex)
    m[:, 0, 0] = 1+1j*y*B[0]
    m[:, 0, 1] = 1
    m[:, 1:, 0] = 1j*y[:, None]*(C*B[0]+B[1:])
    m[:, 1:, 1] = C
    for j in range(2, n):
        m[:, j-1, j] = 1
    return m


def defects(method, y):
    """Select the single outside root on a subinterval certified in proof.py."""
    roots = np.linalg.eigvals(matrix(method, y))
    ix = np.argmax(abs(roots), axis=1)
    idx = np.arange(len(roots)), ix
    root = roots[idx]
    roots[idx] = 0
    return np.abs(y-np.angle(root)), -np.log(abs(root)), abs(roots).max(axis=1)


def effective(method, limit, phase_tol, loss_tol):
    def residual(y):
        lag, loss, _ = defects(method, y)
        return np.maximum(lag/phase_tol, loss/loss_tol) - y
    grid = np.linspace(1e-3, limit, 2001)
    first = int(np.flatnonzero(residual(grid) >= 0)[0])
    assert first > 0
    return brentq(lambda y: residual(y).item(), grid[first-1], grid[first], xtol=1e-12)


def linear(method, limit):
    lag, loss, parasite = defects(method, .60)
    # Independent polynomial check for the transposed eigenproblem.
    A, B, _ = method.arrays()
    roots = np.roots(np.r_[1, -A-0.6j*B])
    assert max(abs(np.polyval(np.r_[1, -A-0.6j*B],
                              np.linalg.eigvals(matrix(method, [.60])[0])))) < 5e-13
    assert abs(-np.log(max(abs(roots))) - loss.item()) < 1e-13
    m = matrix(method, np.arange(61)/100)
    power = np.broadcast_to(np.eye(method.steps), m.shape)
    gain = 1.
    for _ in range(32):
        power = m @ power
        gain = max(gain, float(np.linalg.norm(power, ord=2, axis=(1, 2)).max()))
    turn = matrix(method, .10)[0]
    alternating = max(abs(np.linalg.eigvals(turn.conj() @ turn)))
    assert alternating > 441/400
    return dict(lag_at_060=lag.item(), loss_at_060=loss.item(),
                parasite_at_060=parasite.item(), max_matrix_power_sampled=gain,
                alternating_two_step_radius=float(alternating),
                radius_for_phase_002_loss_0005=effective(method, limit, .02, .005),
                radius_for_phase_005_loss_001=effective(method, limit, .05, .01))


# w' = -D(w-q) + i [1.3 + .35 cos(.7t) + .2|w-q|²] (w-q).
D = .13
Q = .22-.11j
Y0 = .87+.26j
T = 6.


def exact(t):
    theta = 1.3*t+.5*np.sin(.7*t)-.2*abs(Y0)**2*np.expm1(-2*D*t)/(2*D)
    return Q + Y0*np.exp(-D*t+1j*theta)


def integrate(method, steps, direct=False, single=False, compensate=False):
    """Full-history Lawson multistep or transposed form. Independent histories."""
    real, complex_type = (np.float32, np.complex64) if single else (np.float64, np.complex128)
    h, q = real(T/steps), complex_type(Q)
    calls = 0
    A, B, C = [a.astype(real) for a in method.arrays()]
    E, em1 = real(np.exp(-D*h)), real(np.expm1(-D*h))
    shift = np.zeros(method.steps-1, dtype=complex_type)
    carry = complex_type(0)
    fields = np.empty(steps+1, dtype=complex_type)
    fields[0] = complex_type(Q+Y0)
    forcing = np.empty(steps, dtype=complex_type)
    powers = E**np.arange(1, method.steps+1, dtype=real)

    def rhs(t, w):
        nonlocal calls
        calls += 1
        z = w-q
        return complex_type(1j*(1.3+.35*np.cos(.7*t)+.2*abs(z)**2)*z)

    for i in range(steps):
        t = real(i)*h
        w = fields[i]
        g = forcing[i] = rhs(t, w)
        startup = i < method.steps-1
        if startup:
            def stage(s, v):
                return complex_type(np.exp(D*s)*rhs(t+s, q+np.exp(-D*s)*v))

            k2 = stage(h/2, w-q+h*g/2)
            k3 = stage(h/2, w-q+h*k2/2)
            k4 = stage(h, w-q+h*k3)
            d = E*h*(g+2*k2+2*k3+k4)/6
        if direct:
            if startup:
                fields[i+1] = q+E*(w-q)+d
            else:
                previous = i-np.arange(method.steps)
                fields[i+1] = q + powers @ (A*(fields[previous]-q)+h*B*forcing[previous])
            continue
        if not startup:
            d = E*(h*B[0]*g+shift[0])
        for j in range(method.steps-1):
            future = shift[j+1] if j < method.steps-2 else complex_type(0)
            shift[j] = C[j]*d+E*(h*B[j+1]*g+future)
        increment = em1*(w-q)+d-carry
        fields[i+1] = w+increment
        if compensate:
            carry = (fields[i+1]-w)-increment
    assert calls == steps + 3*(method.steps-1)
    return fields, calls


def nonlinear(method):
    reference = exact(T)
    rows, previous = [], None
    for steps in (50, 100, 200, 400, 800):
        t, work = integrate(method, steps)
        h, _ = integrate(method, steps, direct=True)
        err = float(abs(t[-1]-reference))
        agreement = float(np.max(abs(t-h)))
        assert agreement < 2e-12
        row = dict(steps=steps, rhs=work, abs_error=err, transpose_max_diff=agreement)
        if previous is not None:
            row["order"] = float(np.log2(previous/err))
        previous = err
        rows.append(row)
    assert 3.90 < rows[-1]["order"] < 4.10
    equal = {}
    for budget in (80, 128, 256, 512):
        t, work = integrate(method, budget-3*(method.steps-1))
        assert work == budget
        equal[str(budget)] = float(abs(t[-1]-reference))
    single = {}
    for compensate in (False, True):
        t, _ = integrate(method, 400, single=True, compensate=compensate)
        assert t.dtype == np.complex64
        single["compensated" if compensate else "plain"] = float(abs(complex(t[-1])-reference))
    return dict(same_steps=rows, same_rhs=equal, single_at_400=single)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    out = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)
    for scheme, cap in zip(SCHEMES, (.6, .73, .75), strict=True):
        out[scheme.label] = dict(linear=linear(scheme, cap), nonlinear=nonlinear(scheme))
    print(json.dumps(out, indent=2, allow_nan=False))
