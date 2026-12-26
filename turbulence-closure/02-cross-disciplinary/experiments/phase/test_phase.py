"""Numerical regression and non-triad stress tests for the one-step diagnostics."""
from mpmath import mp

from certificates import diagnostic, kernel, phase_move, project, radius, rotate, weights
from check import check
from residual import linear_flux, predictor
from solver import (A, B, C, condition, disk, flux, moment, neg, norm2, ordered_at,
                    q, series_eval, solve)

mp.dps = 80
TOL = mp.mpf("1e-64")


def populated(K, phase):
    w = {}
    for k in disk(K):
        if k > (0, 0):
            w[k] = mp.exp(mp.j * phase * (3*k[0] + 7*k[1] + q(k))) / q(k)
            w[neg(k)] = mp.conj(w[k])
    return w


def test_all_recorded_outcomes():
    check()


def test_dual_invariant_conservation_and_triads():
    w = populated(4, mp.mpf(".271"))
    nonlinear = {k: ordered_at(k, w) for k in w}
    for n in [0, 1]:
        assert abs(mp.fsum(mp.re(mp.conj(w[k])*v)/q(k)**n for k,v in nonlinear.items())) < TOL
    assert abs(flux(w)-diagnostic(w, 4)) < TOL


def test_derivative_of_full_flux():
    v = populated(4, mp.mpf(".17"))
    e = populated(5, mp.mpf(".23"))
    def fun(t):
        return flux({k: v.get(k, 0) + t*e[k] for k in e})
    numerical = (fun(1)-fun(-1))/2 - flux(e)  # J is cubic
    direct = mp.re(mp.fsum(c*e.get(k, 0) for k,c in linear_flux(v).items()))
    assert abs(numerical-direct) < TOL


def test_partial_rotation_and_fourier_symmetry():
    w = condition("phase")[0]
    trial, theta, cert, x, z, p = phase_move(w, 4, 20, 1)
    assert 0 < z < p and cert > (z-x)**2 and abs(theta) <= mp.pi
    assert all(abs(abs(trial[k])-abs(w[k])) < TOL for k in w)
    assert abs(trial[C]-mp.conj(trial[neg(C)])) < TOL
    v = populated(4, mp.mpf(".23"))
    a = flux(v)
    b = (a + flux(rotate(v, mp.pi, A)))/2
    sin = flux(rotate(v, mp.pi/2, A)) - b
    angle = mp.mpf(".51")
    assert abs(flux(rotate(v, angle, A))-b-(a-b)*mp.cos(angle)-sin*mp.sin(angle)) < TOL


def test_nonzero_hidden_tail():
    u, f, nu, alpha = condition("phase")
    hidden = {(1, 4): mp.j/5, (-1, -4): -mp.j/5}
    h = mp.mpf(".0001")
    fine = solve(u|hidden, f, nu, alpha, 8, degree=8).value(h)
    p, d, rl, rh, H = radius(u, f, nu, alpha, h, 4, norm2(hidden))
    low = {k:v for k,v in fine.items() if q(k) <= 16}
    assert all(abs(low.get(k, 0)-p[k]) <= d[k] for k in p)
    assert abs(flux(low)-diagnostic(p, 4)) < rl
    assert abs(flux(fine)-flux(low)) < rh
    assert norm2({k:v for k,v in fine.items() if q(k)>16}) <= H


def test_kernel_zero_and_damped_limits():
    h = mp.mpf(".002")
    for j in range(3):
        assert abs(kernel(j, 0, h) - h**(j+1)/(j+1)) < TOL
        assert abs(kernel(j, 0, h, True) - h**(j+1)/((j+1)*(j+2))) < TOL
        g = mp.mpf(".672")
        for mean in (True, False):
            def func(t):
                z = mp.exp(-g*(h-t))
                return ((1-z)/(g*h) if mean else z)*t**j
            assert abs(kernel(j, g, h, mean)-mp.quad(func, [0, h])) < TOL


def test_average_and_boundary():
    st = condition("negative")
    ng = solve(*st, 4, 3, mp.one/8, 6)
    mean = ng.mean_coeffs(4, 0)
    h = mp.mpf(".001")
    avg = series_eval(mean, h)
    independent = mp.quad(lambda t: abs(ng.value(t)[A])**2, [0, h])/h
    assert abs(avg[1]-independent) < TOL
    a = weights(4, mp.one/8)
    z, _ = project(avg, a, 0)
    exact, _ = project(avg, a, 0, strict=True)
    assert moment(z, a) > 0 and abs(moment(exact, a)) < TOL


def test_untruncated_predictor_matches_initial_support():
    st = condition("phase")
    p = predictor(*st, 2)
    fine = solve(*st, 8, degree=2)
    for left, right in zip(p.terms, fine.coeffs, strict=True):
        assert max(abs(left.get(k, 0)-right.get(k, 0)) for k in left.keys()|right.keys()) < TOL
