"""Exploratory a priori total-flux disks from an untruncated, sparse Taylor predictor."""

from dataclasses import dataclass
from mpmath import mp

from solver import cross, disk, flux, neg, norm2, ordered_at, q, series_eval, sub


def rhs_coefficient(terms, n, force, nu, alpha):
    """Coefficient n of the full, unfiltered vorticity RHS. No fine-grid input."""
    out = force.copy() if not n else {}
    if n < len(terms):
        for k, wk in terms[n].items():
            out[k] = out.get(k, 0) - (alpha + nu * q(k)) * wk
    for j, u in enumerate(terms):
        if not 0 <= n - j < len(terms):
            continue
        for p, wp in u.items():
            for r, wr in terms[n - j].items():
                if cross(p, r):
                    k = p[0] + r[0], p[1] + r[1]
                    out[k] = out.get(k, 0) - cross(p, r) * wp * wr / q(p)
    return {k: v for k, v in out.items() if v}


def linear_flux(v):
    """Complex coefficients c with dJ(v)[e] = Re sum_p c_p e_p (no conjugation)."""
    c = {}
    for k in disk(1):
        c[neg(k)] = c.get(neg(k), 0) - ordered_at(k, v)
        for r, vr in v.items():
            p = sub(k, r)
            if cross(p, r):
                sym = cross(p, r) * (mp.one / q(r) - mp.one / q(p))
                c[p] = c.get(p, 0) - v.get(neg(k), 0) * sym * vr
    return c


@dataclass
class Predictor:
    terms: list
    defects: list
    gradient: list

    def at(self, h):
        G = mp.fsum(g * h ** j for j, g in enumerate(self.gradient))
        E = mp.exp(h * G) * mp.fsum(r * h ** (n + 1) / (n + 1)
                                     for n, r in enumerate(self.defects))
        v = series_eval(self.terms, h)
        M = norm2(v)
        M_R = norm2({k: v.get(k, 0) for k in disk(1)})
        N_R = norm2({k: ordered_at(k, v) for k in disk(1)})
        size = mp.sqrt(len(disk(1)))
        simple = E * (N_R + size * (M_R + E) * (2 * M + E))
        linear = norm2(linear_flux(v)) * E + size * E ** 2 * (2 * M + M_R + E)
        return v, flux(v), E, simple, linear


def predictor(u, force, nu, alpha, degree):
    terms = [u.copy()]
    for n in range(degree):
        rhs = rhs_coefficient(terms, n, force, nu, alpha)
        terms.append({k: v / (n + 1) for k, v in rhs.items()})
    defect = [mp.zero] * degree + [
        norm2(rhs_coefficient(terms, n, force, nu, alpha)) for n in range(degree, 2 * degree + 1)]
    gradient = [mp.fsum(mp.sqrt(q(k)) * abs(v) for k, v in entry.items())
                for entry in terms]
    return Predictor(terms, defect, gradient)
