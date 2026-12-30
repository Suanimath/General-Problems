"""Exact arithmetic checks of the two ABCD coordinate systems.

Synthetic fractions are separate from the physical catalog challenge.
The vector identity uses an arbitrary line in the front glass. It
does not assume that a physical sphere is actually reached.
"""

from fractions import Fraction as F
import random, json, sys
from pathlib import Path


def mat(u, v):
    a, b, c, d = u
    p, q, r, s = v
    return a * p + b * r, a * q + b * s, c * p + d * r, c * q + d * s


def stack(*rows):
    out = (1, 0, 0, 1)
    for m in rows:
        out = mat(m, out)
    return out


def power(k):
    return 1, 0, -k, 1


def space(t):
    return 1, t, 0, 1


def sub(u, v):
    return tuple(a - b for a, b in zip(u, v))


def scale(k, x):
    return tuple(k * a for a in x)


def add(u, v):
    return tuple(a + b for a, b in zip(u, v))


def cross(u, v):
    a, b, c = u
    x, y, z = v
    return b * z - c * y, c * x - a * z, a * y - b * x


def run(tag="r5ast_id"):
    rng = random.Random(69306)
    r = lambda k=12: F(rng.randrange(-k, k + 1), k)
    n = 0
    air = 0
    cement = 0
    witness = 0
    rare = 0
    ex = (F(0), F(0), F(1))
    for i in range(480):
        m = F(17, 10) + r() / 3
        N = F(17, 10) + r() / 3
        if N == m:
            continue
        a, b, c, d = stack(space(r()), power(r()), space(2 + r()), power(r()), space(r()))
        if b <= 0:
            continue
        k, p, q, g = r(), r() / 2, r() / 2, r() / 8
        j = p + q - g * p * q
        if 1 - g * q - j * k:
            t = (b - (F(1) - g * p) * k - g) / (1 - g * q - j * k)
            l = (F(1) - g * p - j * t - a) / b
            x = (1 - g * q - j * k - d) / b
            M = stack(power(l), space(k), power(p), space(g), power(q), space(t), power(x))
            assert M == (a, b, c, d)
            air += 1
            if j:
                Z = stack(power(l), space(k + g * q / j), power(j), space(t + g * p / j), power(x))
                assert M == Z
                cement += 1
        rho = F(1) if i % 9 == 0 else N if i % 9 == 1 else 1 + r()
        s = 1 + r() / 2
        z = 1 + rho * s
        if not z:
            continue
        k = b * s / z
        t = b / z
        l = (rho - a) / b
        K = (1 - rho) * z / b
        x = (1 - d - (1 - rho) * s) / b
        assert (a, b, c, d) == stack(power(l), space(k), power(K), space(t), power(x))
        P0 = ((rho - a) / N + (1 - rho) / (N * m) + (1 - d) / m) / b
        P1 = (1 - rho) * (rho - N) / (N * m * b)
        assert l / N + K / (N * m) + x / m == P0 + P1 * s
        rare += int(P1 == 0)
        c8 = K / (m - N)
        xi = (1 - rho) / (b * (m - N))
        for k0 in range(4):
            # rational unit directions via inverse stereographic projection
            i1, i2 = r() / 3, r() / 3
            ss = i1 * i1 + i2 * i2
            v = scale(1 / (1 + ss), (2 * i1, 2 * i2, 1 - ss))
            u = scale(N + r() / 50, v)
            Q = (r(), r(), F(0))
            R = sub(add(Q, scale(r() * 10, v)), scale(N * k, ex))
            P = cross(u, ex)
            L = cross(Q, u)
            normal = sub(ex, scale(c8, R))
            J = cross(u, normal)
            out = add(add(P, scale(xi, L)), scale(s * xi, add(scale(rho, L), scale(N * b, P))))
            assert J == out
            witness += 1
        n += 1
    status = dict(
        seed=69306, nominal=480, air=air, contact=cement, chart=n, neutral=rare, momentum=witness
    )
    print(status, flush=True)
    assert n > 250 and air > 250 and rare > 30
    assert tag.startswith("r5ast_")
    Path("runs/" + tag + ".json").write_text(json.dumps(status, indent=1) + "\n")


if __name__ == "__main__":
    run(*sys.argv[1:])
