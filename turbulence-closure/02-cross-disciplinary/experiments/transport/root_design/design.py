"""Reproducible frequency-domain screen. Run proof.py for the exact certificates."""

import argparse
import itertools
import json

import numpy as np
from schemes import FOUR, SIX


def convolve(a, b):
    out = [0]*(len(a)+len(b)-1)
    for j, x in enumerate(a):
        for k, y in enumerate(b):
            out[j+k] += x*y
    return out


def real(r):
    return [1, (1-r)/(1+r)]  # zero at -r


def pair(r, x):
    d = 1-2*r*x+r*r
    return [1, 2*(1-r*r)/d, (1+2*r*x+r*r)/d]


def cayley_coefficients(x):
    """Parameterize the extra zero-stable roots, then complete order four."""
    a, b, c, d, e, *tail = x
    if tail:
        R = convolve(real(a), convolve(pair(b, c), pair(d, e)))
        c5, loss = tail
    else:
        R = convolve(convolve(real(a), pair(b, c)), real(d))
        c5, loss = e, None
    ideal = convolve(R, [1, 0, -1/3, 0, -4/45])
    S = ideal[:4] + [ideal[4]-16*c5]
    if loss is not None:
        S.append(ideal[5]-16*R[1]*c5+32*loss)
    S.append(-sum(S))  # explicitness
    return R, S


def transform(n):
    z = np.poly1d([1, 0])
    return np.array([((z-1)**j*(z+1)**(n-j)).c for j in range(n+1)]).T


T = {n: transform(n) for n in range(3, 7)}


def from_cayley(R, S):
    n = len(R)
    U = T[n-1] @ np.asarray(np.broadcast_arrays(*R)) / sum(R)
    A = U - np.concatenate((U[1:], np.zeros_like(U[:1])))
    B = T[n][1:] @ np.asarray(np.broadcast_arrays(*S)) / (2*sum(R))
    return A, B, -U[1:]


def to_cayley(C, B):
    n = len(B)
    R = T[n-1] @ np.vstack((np.ones_like(C[:1]), -C))
    S = T[n] @ np.vstack((np.zeros_like(B[:1]), B))
    return R / R[0], S / R[0]


def real_roots(poly):
    """Real roots up to degree three. Screen only nonzero leading terms."""
    if len(poly) == 2:
        a, b = poly
        return [-a/b]
    if len(poly) == 3:
        c, b, a = poly
        D = b*b-4*a*c
        d = np.sqrt(np.maximum(D, 0))
        return [np.where(D >= 0, (-b+k*d)/(2*a), -1) for k in (-1, 1)]
    d, c, b, a = poly
    b, c, d = b/a, c/a, d/a
    p, q = c-b*b/3, (2*b*b/27-c/3)*b+d
    D = q*q/4+p*p*p/27
    v = np.cbrt(-q/2-np.copysign(np.sqrt(np.maximum(0, D)), q))
    single = v - p/(3*v) - b/3
    m = 2*np.sqrt(np.maximum(-p/3, 1e-30))
    theta = np.arccos(np.clip(-4*q/m**3, -1, 1))/3
    return [np.where(D <= 0, m*np.cos(theta+angle)-b/3, single)
            for angle in (0, 2*np.pi/3, -2*np.pi/3)]


def ev(poly, z):
    p = poly[-1]
    for v in poly[-2::-1]:
        p = v+z*p
    return p


def radius(R, S):
    """Intersect Re[2iv R(iv) conj(S(iv))]=0, with u=v²."""
    p = convolve(R[1::2], S[::2])
    q = convolve(R[::2], S[1::2])
    difference = itertools.zip_longest(p, q, fillvalue=0)
    coeff = [(-1)**j*(a-b) for j, (a, b) in enumerate(difference) if j >= 2]
    edge = np.inf
    for u in real_roots(coeff):
        w = 1j*np.sqrt(np.maximum(u, 0))
        edge = np.minimum(edge, np.where(u > 0, abs(2*w*ev(R, w)/ev(S, w)), np.inf))
    return np.where(coeff[-1] != 0, edge, np.inf)


def primary(R, S, y):
    w = 1j*np.tan(y/2)
    f = [-1j*y*S[0]]+[2*a-1j*y*b for a, b in zip(R, S[1:], strict=True)]
    df = [j*a for j, a in enumerate(f) if j]
    for _ in range(5):
        w = w-ev(f, w)/ev(df, w)
    z = (1+w)/(1-w)
    return -np.log(abs(z)), y-np.angle(z), abs(ev(f, w))


def parasite_excess(A, B, y, root, cap):
    """Deflate the physical root, then check Schur reflection coefficients."""
    q = [np.ones_like(root)]
    for j in range(len(A)-1):
        q.append(q[-1]*root - A[j] - 1j*y*B[j])
    q = np.asarray(q)
    scale = cap**np.arange(0, -len(A), -1)
    q = q*scale.reshape((-1,) + (1,)*(q.ndim-1))
    excess = 0
    for _ in range(len(A)-1):
        k = q[-1]/np.conj(q[0])
        excess = np.maximum(excess, abs(k)-1)
        q = q[:-1]-k*q[:0:-1].conj()
    return np.max(np.minimum(1, excess), axis=0)


def evaluate(R, S, cap):
    A, B, C = from_cayley(R, S)
    ideal = convolve(R, [1, 0, -1/3, 0, -4/45])
    p = (ideal[4]-S[4])/16
    d = (ideal[5]-S[5]-16*R[1]*p)/32
    edge = radius(R, S)
    y = np.array([.15, .30, .45, .55, .60])[:, None]
    dm, lag, err = primary(R, S, y)
    loss = np.maximum(-d, np.max(dm/y**6, axis=0))
    phase = np.maximum(abs(p), np.max(abs(lag)/y**5, axis=0))
    excess = parasite_excess(A, B, y, np.exp(-dm+1j*(y-lag)), cap)
    gate = ((d < -1e-5) & (edge < 1.0001) & (np.max(err, axis=0) < 1e-5)
            & (np.max(abs(lag), axis=0) < .06))
    return edge, p, d, phase, loss, excess, np.abs(B).sum(axis=0), abs(C).max(axis=0), gate


def refit(n, target):
    """Optional continuous seed search. Single worker and a fixed random seed."""
    from scipy.optimize import differential_evolution
    bounds = [(0.15, .968), (.45, .968)]
    if n == 5:
        bounds += [(.25, .75), (-.65, .8), (.12, .23)]
    else:
        bounds += [(.32, .70), (.45, .968), (-.95, .75), (.10, .23), (.0007, .055)]
    bmax = 9 if n == 5 else 16

    def objective(x):
        e, p, _, phase, loss, excess, b, c, ok = evaluate(*cayley_coefficients(x), .978)
        cost = np.where(ok, .6*abs(p)+.4*phase+.19*loss-.04*e, 10.)
        cost += .9*np.maximum(0, loss-.026)+2.4*np.maximum(0, target-e)
        cost += .035*np.maximum(0, b-bmax)+.05*np.maximum(0, c-1.1)+.50*excess
        return np.nan_to_num(cost, nan=200, posinf=200, neginf=200)

    result = differential_evolution(
        objective, bounds, popsize=13, seed=8, vectorized=True, workers=1,
        updating='deferred', maxiter=280, tol=1e-8, polish=False,
    )
    _, B, C = from_cayley(*cayley_coefficients(result.x))
    return np.rint(np.r_[C, B[4:]]*512).astype(int).tolist()


# Round the continuous seeds once, so the lattice check is independent of
# changes to SciPy's stochastic optimizer across releases.
CENTERS = {
    5: [[37, 9, -465, 25, -3], [4, 48, -461, -37, -5]],
    6: [[395, -241, -469, 348, -223, 547, -4], [436, -220, -479, 369, -211, 511, -3]],
}


def lattice(n):
    if n == 4:
        a, p, q = np.array(np.meshgrid(range(52, 63), range(48, 89), range(48, 63))).reshape(3, -1)
        # rho=(z-1)(z+a/64)(z²-p/64*z+q/64)
        keep = (a/64 < .96) & (q/64 < .96**2)
        return 4096, np.array([64*(p-a), a*p-64*q, -a*q])[:, keep]
    width = 3 if n == 5 else 2
    values = range(-width, width+1)
    delta = np.array(list(itertools.product(values, repeat=2*n-5))).T
    return 512, np.hstack([delta + np.array(c)[:, None] for c in CENTERS[n]])


def complete(n, D, coordinates):
    """Order conditions as integrated cubic Lagrange interpolation."""
    j = np.arange(n)
    vandermonde = np.array([(-i)**j[:4] for i in range(n)]).T
    integrals = np.array([((1-j)**k-(-j)**k)/k for k in range(1, 5)])
    rhs = np.hstack((integrals, -vandermonde[:, 4:]))
    matrix = np.rint(24*np.linalg.solve(vandermonde[:, :4], rhs)).astype(int)
    matrix[:, 1:n] *= -1
    head = matrix @ np.vstack((np.full(coordinates.shape[1], D), coordinates))
    keep = np.all(head % 3 == 0, axis=0)
    C = coordinates[:n-1, keep]
    B = np.vstack((head[:, keep]//3, 8*coordinates[n-1:, keep]))
    return C, B


def select(n):
    D, points = lattice(n)
    C, B = complete(n, D, points)
    R, S = to_cayley(C/D, B/(8*D))
    if n == 4:
        edge = radius(R, S)
        dm, lag, err = primary(R, S, .60)
        good = ((dm > 0) & (dm < .005) & (abs(lag) < .022) & (err < 1e-6)
                & (edge < 1) & (edge > .67))
        cost = -edge
    else:
        edge, p, d, phase, loss, excess, b, c, good = evaluate(R, S, .972)
        y = np.array([0., .635, .67])[:, None]
        dm, lag, err = primary(R, S, y)
        A, _, _ = from_cayley(R, S)
        extra = parasite_excess(A, B/(8*D), y, np.exp(-dm+1j*(y-lag)), .972)
        good &= ((edge >= .755) & (p > 0) & (p < .24) & (d > -.05) & (loss < .07)
                 & (excess < 1e-5) & (extra < 1e-5) & (err.max(axis=0) < 1e-6)
                 & (b < 17) & (c <= 1))
        cost = (.55*p+.45*phase+.25*loss+.15*np.maximum(loss-.03, 0)
                -.08*(edge-.755)+.001*np.maximum(b-8, 0))
    assert good.any()
    i = np.argmin(np.where(good, cost, np.inf))
    if n in (4, 6):
        _, expected_B, expected_C = (FOUR if n == 4 else SIX).arrays()
        np.testing.assert_array_equal(C[:, i]/D, expected_C)
        np.testing.assert_array_equal(B[:, i]/(8*D), expected_B)
    return dict(steps=n, lattice=points.shape[1], dyadic=C.shape[1], kept=int(good.sum()),
                radius=float(edge[i]), C_over_D=C[:, i].tolist(), B_over_8D=B[:, i].tolist(),
                D=D, objective=float(cost[i]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true", help="Regenerate exploratory SciPy seeds")
    args = parser.parse_args()
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if args.refit:
            print(json.dumps({n: [refit(n, t) for t in (.75, .77)] for n in (5, 6)}))
        else:
            print(json.dumps([select(n) for n in (4, 5, 6)], indent=2))
