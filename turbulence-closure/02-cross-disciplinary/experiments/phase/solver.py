"""Alias-free disk Galerkin and filtered NGM Taylor solvers, using both signs of k."""

from dataclasses import dataclass
from functools import lru_cache

from mpmath import mp

A = (1, 0)
B = (0, 2)
C = (-1, -2)


def q(k):
    return k[0] ** 2 + k[1] ** 2


def neg(k):
    return -k[0], -k[1]


def sub(k, p):
    return k[0] - p[0], k[1] - p[1]


def cross(p, r):
    return p[0] * r[1] - p[1] * r[0]


@lru_cache(None)
def disk(K):
    return tuple((i, j) for i in range(-K, K + 1) for j in range(-K, K + 1)
                 if 0 < i * i + j * j <= K * K)


@lru_cache(None)
def shells(K):
    return tuple(sorted({q(k) for k in disk(K)}))


def norm1(w):
    return mp.fsum(abs(x) for x in w.values())


def norm2(w):
    return mp.sqrt(mp.fsum(abs(x) ** 2 for x in w.values()))


def diff1(v, w):
    return mp.fsum(abs(v.get(k, 0) - w.get(k, 0)) for k in v.keys() | w.keys())


def condition(name):
    """Physical vorticity and constant forcing. No prescribed theoretical derivative."""
    xi, nu = {"negative": (-1, ".001"), "viscous": (-1, ".05"),
              "positive": (1, ".001"), "phase": (mp.j, ".001")}[name]
    u = {A: mp.one, B: mp.mpf(2), C: xi * mp.sqrt(15)}
    u.update({neg(k): mp.conj(v) for k, v in u.items()})
    f = {B: mp.mpf(".2"), neg(B): mp.mpf(".2")}
    return u, f, mp.mpf(nu), mp.mpf(".03")


def polynomial(x, m):
    return 1 + x + x ** 2 / 2 + (x ** 3 / 6 if m == 3 else 0)


@lru_cache(None)
def _pairs(K, m, s, dps):
    """Merged unordered coefficients. Store both orders for two unequal series degrees."""
    grid = disk(K)
    out = {p: {} for p in grid}
    largest = mp.zero
    factors = {}
    for i, p in enumerate(grid):
        for r in grid[i + 1:]:
            k = p[0] + r[0], p[1] + r[1]
            if k not in out or q(p) == q(r) or not cross(p, r):
                continue
            G = mp.mpf(cross(p, r) * (q(p) - q(r))) / (q(p) * q(r))
            if m:
                dot = p[0] * r[0] + p[1] * r[1]
                if dot not in factors:
                    factors[dot] = polynomial(-2 * s * dot, m)
                G *= factors[dot]
            out[p][r] = out[r][p] = (k, G)
            largest = max(largest, abs(G))
    return out, largest / 2  # l1 operator bound of the symmetric bilinear form


def add_pairs(rhs, v, w, table, same):
    for p, vp in v.items():
        row = table[p]
        for r, wr in w.items():
            if same and p >= r:
                continue
            entry = row.get(r)
            if entry:
                k, factor = entry
                rhs[k] = rhs.get(k, 0) + factor * vp * wr


def ordered_at(k, w, m=0, s=0):
    """Unmerged -u·∇ω at one k, for diagnostics and an independent derivative check."""
    acc = mp.zero
    for p, wp in w.items():
        r = sub(k, p)
        if r in w and cross(p, r):
            t = -mp.mpf(cross(p, r)) / q(p)
            if m:
                x = s * (q(p) + q(r) - q(k))
                t *= mp.fsum(x ** j / mp.factorial(j) for j in range(m + 1))
            acc += t * wp * w[r]
    return acc


def flux(w):
    """Outward energy flux of the unit shell, with every available input mode."""
    return -mp.fsum(mp.re(mp.conj(w[k]) * ordered_at(k, w)) / q(k)
                    for k in disk(1) if k in w)


def scalar(w, k):
    return w.get(k, 0)


def energy(w, K, s=0):
    g2 = {j: mp.exp(-2 * s * j) for j in shells(K)}
    out = {j: mp.zero for j in g2}
    for k, v in w.items():
        j = q(k)
        if j in g2:
            out[j] += g2[j] * abs(v) ** 2 / (2 * j)
    return out


def moment(x, weights):
    return mp.fsum(weights[j] * z for j, z in x.items())


def sqdist(x, y):
    return mp.fsum(abs(z - y[j]) ** 2 for j, z in x.items())


def series_eval(coeffs, h):
    out = {}
    for a in reversed(coeffs):
        for k in out:
            out[k] *= h
        for k, z in a.items():
            out[k] = out.get(k, 0) + z
    return out


@dataclass
class Series:
    K: int
    m: int
    s: object
    coeffs: list
    bilinear: object
    damping: object
    sizes: tuple

    def decode(self, v, cutoff=None):
        upto = (cutoff or self.K) ** 2
        return {k: v0 * mp.exp(self.s * q(k)) for k, v0 in v.items() if q(k) <= upto}

    def value(self, h, drop=0):
        return series_eval(self.coeffs[:len(self.coeffs) - drop], h)

    def mean_coeffs(self, K, s):
        """Integrate the squared modulus of the time polynomial, retaining degree 2N."""
        out = [{j: mp.zero for j in shells(K)} for _ in range(2 * len(self.coeffs) - 1)]
        wt = {j: mp.exp(-2 * s * j) / (2 * j) for j in shells(K)}
        for i, u in enumerate(self.coeffs):
            for n, v in enumerate(self.coeffs[:i + 1]):
                factor = mp.mpf(2 if i != n else 1) / (i + n + 1)
                for k in u.keys() & v.keys():
                    j = q(k)
                    if j in wt:
                        out[i + n][j] += factor * wt[j] * mp.re(u[k] * mp.conj(v[k]))
        return out

    def tail(self, h):
        """Uniform l1 Taylor error bound from the polynomial defect, omitting roundoff."""
        N = len(self.sizes) - 1
        a = [v * h ** i for i, v in enumerate(self.sizes)]
        R = self.damping * a[N] + self.bilinear * mp.fsum(
            ai * aj for i, ai in enumerate(a) for j, aj in enumerate(a) if i + j >= N)
        L = self.damping + self.bilinear * (2 * mp.fsum(a) + 1)
        result = h * R * mp.exp(h * L)
        if result >= 1:
            raise ArithmeticError("Taylor error bootstrap inconclusive")
        return result


def solve(u, force, nu, alpha, K, m=0, s=0, degree=12):
    """m=0 is unfiltered Galerkin. m=2,3 evolve g*omega, starting from g*u."""
    assert (m == 0 and s == 0) or (m in (2, 3) and s > 0)
    table, bilinear = _pairs(K, m, s, mp.dps)
    assert set(u) | set(force) <= table.keys()
    g = {k: mp.exp(-s * q(k)) for k in table}
    gamma = {k: alpha + nu * q(k) for k in table}
    coeffs = [{k: g[k] * x for k, x in u.items()}]
    for n in range(degree):
        rhs = {k: -gamma[k] * x for k, x in coeffs[n].items()}
        if n == 0:
            for k, x in force.items():
                rhs[k] = rhs.get(k, 0) + g[k] * x
        for j in range(n // 2 + 1):
            add_pairs(rhs, coeffs[j], coeffs[n-j], table, 2 * j == n)
        coeffs.append({k: x / (n + 1) for k, x in rhs.items() if x})
    return Series(K, m, s, coeffs, bilinear, max(gamma.values()), tuple(map(norm1, coeffs)))
