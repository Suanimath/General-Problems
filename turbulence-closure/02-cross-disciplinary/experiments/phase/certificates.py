"""Corrections from the observed start and the trial endpoint. No fine endpoint input."""

from functools import lru_cache
from mpmath import mp

from solver import C, cross, disk, moment, neg, norm2, ordered_at, q, shells


def weights(K, s):
    return {j: (j - 4) * mp.exp(2 * s * j) for j in shells(K)}


def kernel(j, rate, h, mean=False):
    """Convolution e^(-rate*t) * t^j (or its mean) without short-step cancellation."""
    n = j + 1 + int(mean)
    term = h ** (j + 1) * mp.factorial(j) / mp.factorial(n)
    acc = term
    while term:
        n += 1
        term *= -rate * h / n
        if abs(term) <= abs(acc) * mp.eps:
            break
        acc += term
    return acc


def spectral_bound(u, force, nu, alpha, h, mean):
    """S9 with D_plus=0, all initially nonzero modes known and no hidden initial tail."""
    Q = norm2(u) + h * norm2(force)
    rate = 2 * (alpha + 4 * nu)
    total = mp.zero
    for k, v in u.items():
        j = q(k)
        if j == 4:
            continue
        M = (alpha + nu * j) * Q + mp.sqrt(j) * Q ** 2 + abs(force.get(k, 0))
        t = min(h, abs(v) / M)
        # Integrate only up to extinction t. For a mean, integrate the decaying tail too.
        for i, coef in enumerate((abs(v) ** 2, -2 * abs(v) * M, M ** 2)):
            val = kernel(i, rate, t)
            if mean:
                val = (t * kernel(i, rate, t, True) + val * kernel(0, rate, h-t)) / h
            else:
                val *= mp.exp(-rate * (h-t))
            total += mp.mpf((j-4) ** 2) / (2 * j) * coef * val
    return -2 * nu * total


def project(x, a, b, strict=False):
    """S5 or projection onto both nonnegativity and halfspace by deleting inactive shells."""
    v = max(mp.zero, moment(x, a) - b)
    if not v:
        return x.copy(), mp.zero
    active = set(x)
    while True:
        d = mp.fsum(a[j] ** 2 for j in active)
        if not d:
            raise ValueError("Empty constraint or no negative weights in this experiment")
        lam = (mp.fsum(a[j] * x[j] for j in active) - b) / d
        z = {j: max(mp.zero, x[j] - lam * a[j]) for j in x}
        inactive = {j for j in active if a[j] > 0 and not z[j]}
        if not strict or not inactive:
            break
        active -= inactive
    cert = mp.fsum((x[j] - z[j]) ** 2 for j in x) if strict else v ** 2 / d
    return z, cert


@lru_cache(None)
def _triads(K, dps):
    """Nonzero unit-shell energy flux triads, quotienting permutations and conjugacy."""
    grid = set(disk(K))
    triples = set()
    for i in disk(1):
        for j in disk(K):
            k = (-i[0] - j[0], -i[1] - j[1])
            if k in grid and cross(i, j):
                triple = tuple(sorted((i, j, k)))
                triples.add(min(triple, tuple(sorted(map(neg, triple)))))
    out = []
    for triple in sorted(triples):
        t = mp.zero
        for n, i in enumerate(triple):
            if q(i) == 1:
                j, k = triple[(n+1) % 3], triple[(n+2) % 3]
                t -= 2 * cross(j, k) * (mp.one / q(k) - mp.one / q(j)) / q(i)
        if t:
            out.append((triple, t))
    return tuple(out)


def triads(K):
    return _triads(K, mp.dps)


def diagnostic(w, K):
    return mp.fsum(t * mp.re(w.get(i, 0) * w.get(j, 0) * w.get(k, 0))
                   for (i, j, k), t in triads(K))


def radius(u, force, nu, alpha, h, K, H0=0):
    """R3–R5, low-mode u in vorticity coordinates, all forcing at visible modes."""
    assert set(u) | set(force) <= set(disk(K))
    Q = mp.sqrt(norm2(u) ** 2 + H0 ** 2) + h * norm2(force)
    M = ((nu + alpha) * Q + mp.sqrt(12) * Q ** 2
         + mp.sqrt(mp.fsum(abs(v) ** 2 / q(k) ** 2 for k, v in force.items())))
    center, delta = {}, {}
    for j in shells(K):
        kabs, gamma = mp.sqrt(j), alpha + nu * j
        D, B = kernel(0, gamma, h), kernel(1, gamma, h)
        band = mp.sqrt(mp.fsum(abs(v) ** 2 / q(k) for k, v in u.items()
                               if K - kabs < mp.sqrt(q(k)) <= K))
        U0 = H0 / K
        L0 = kabs * (2 * band * U0 + U0 ** 2)
        L1 = 2 * kabs * M * Q * mp.sqrt(1 + j)
        for k in disk(K):
            if q(k) == j:
                center[k] = (mp.exp(-gamma * h) * u.get(k, 0)
                             + D * (ordered_at(k, u) + force.get(k, 0)))
                delta[k] = kabs * (D * L0 + B * L1)
    r = {k: abs(center[k]) + delta[k] for k in disk(K)}
    rho_l = mp.fsum(abs(t) * (r[i] * r[j] * r[k] - abs(center[i] * center[j] * center[k]))
                    for (i, j, k), t in triads(K))
    H = min(Q, H0 + h * Q ** 2 * mp.sqrt(sum(map(q, disk(K)))))
    U = H / K
    A1 = mp.sqrt(mp.fsum(r[k] ** 2 / q(k) for k in disk(K) if q(k) > (K-1) ** 2))
    rho_h = mp.fsum(r[k] * (2 * A1 * U + U ** 2) for k in disk(1))
    return center, delta, rho_l, rho_h, H


def rotate(w, theta, mode=C):
    out = w.copy()
    if mode in w:
        out[mode] *= mp.exp(mp.j * theta)
        out[neg(mode)] = mp.conj(out[mode])
    return out


def clip(x, l, u):
    return min(u, max(l, x))


def phase_move(w, K, mu, rho, mode=C):
    """P1 on the full circle. Reevaluate F on the actual returned Fourier state."""
    x = diagnostic(w, K)
    p = clip(x, mu - rho, mu + rho)
    if p == x or not w.get(mode, 0):
        return w, mp.zero, mp.zero, x, x, p
    b = (x + diagnostic(rotate(w, mp.pi, mode), K)) / 2
    c = x - b
    sine = diagnostic(rotate(w, mp.pi / 2, mode), K) - b
    amp = mp.hypot(c, sine)
    if not amp:
        return w, mp.zero, mp.zero, x, x, p
    phi = mp.atan2(sine, c)
    angle = mp.acos(clip((p - b) / amp, -1, 1))
    candidates = [theta - 2 * mp.pi * mp.nint(theta / (2 * mp.pi))
                  for theta in (phi + angle, phi - angle)]
    theta = min(candidates, key=abs)
    trial = rotate(w, theta, mode)
    z = diagnostic(trial, K)
    cert = (x - p) ** 2 - (z - p) ** 2
    return trial, theta, cert, x, z, p
