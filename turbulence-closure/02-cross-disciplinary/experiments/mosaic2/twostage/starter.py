"""Optional four-step initializer with eight RHS calls in total.

Build the final-state projection and all register weights using exact moments.
See README.md and verify.py for its scope and numerical application.
"""
from coefficients import FORMULAS, F, complete

THETA = F(9, 16)
SEED = {
    "wide": [[12597, 89334, 91413, -8798], [9891, -38227, -41889, 56001],
             [-32294, 88698, 124276, -145111], [28405, -80401, -133584, 123528],
             [-2540, 15261, 41177, -27939]],
    "phase": [[-1707, 111032, 72483, -10321], [40540, -56154, -11810, 33051],
              [-58362, 63416, -17781, -76140], [30209, -28395, 669, 87699],
              [15281, -25374, -17540, -12147]],
    "half": [[21147, 95309, 140135, -38058], [-132794, 113797, 120505, -98988],
             [131363, -137143, -103126, 112982], [-132851, 141609, 65138, -12381],
             [98185, -171418, -157080, 80376]],
}


def moment(method, j, p):
    """Exact response of y(4)-y(0), V_1(4), ..., V_4(4) to y'=t^p."""
    if not j:
        return F(4**(p+1), p+1)
    c, a, b, d, _, _ = method
    v = 0
    for ell in range(j, 5):
        x = 3+j-ell
        v += (a[ell-1]*F((x+1)**(p+1)-x**(p+1), p+1)
              + b[ell]*x**p+d[ell]*(x+c)**p)
    return v


def weights(name):
    rows = []
    M = [[(j*THETA)**p for j in range(7)] for p in range(3)]
    for j, seed in enumerate(SEED[name]):
        target = [moment(FORMULAS[name], j, p) for p in range(3)]
        b, c, e, f = [F(v, 65536) for v in seed]
        rows.append(complete(M, target, [None, b, c, None, e, f, None]))
    return rows


def floats(name):
    return [list(map(float, row)) for row in weights(name)]


if __name__ == "__main__":
    for name in FORMULAS:
        print(name)
        for row in floats(name):
            print(row)
