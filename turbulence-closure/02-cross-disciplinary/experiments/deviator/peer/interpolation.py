"""Exact minors for the N >= 10 interpolation lemma. Standard library only."""
from fractions import Fraction
from itertools import product
import json


def determinant(matrix):
    """Elimination over Q, including row-swap signs."""
    a = [list(map(Fraction, row)) for row in matrix]
    n = len(a)
    if any(len(row) != n for row in a):
        raise ValueError("square matrix required")
    det = Fraction(1)
    for j in range(n):
        pivot = next((i for i in range(j, n) if a[i][j]), None)
        if pivot is None:
            return 0
        if pivot != j:
            a[j], a[pivot] = a[pivot], a[j]
            det = -det
        det *= a[j][j]
        for i in range(j+1, n):
            if a[i][j]:
                q = a[i][j] / a[j][j]
                for k in range(j, n):
                    a[i][k] -= q * a[j][k]
    if det.denominator != 1:
        raise ArithmeticError("nonintegral determinant of integer matrix")
    return int(det)


def minor(punctured):
    # At a fixed a, take the first b values in increasing order.
    layout = ([(1, 6), (-1, 5), (2, 4), (-2, 3), (3, 2), (-3, 1)]
              if punctured else
              [(0, 7), (1, 7), (-1, 7), (2, 7), (-2, 7), (3, 6), (-3, 5)])
    cap = 5 if punctured else 10
    powers = [(i, j) for i, j in product(range(7), repeat=2) if i+j <= cap]
    domain = [(a, b) for a, b in product(range(-4, 5), repeat=2)
              if abs(a+b) <= 4 and (not punctured or a*b*(a+b))]
    nodes = []
    for x, count in layout:
        nodes.extend([(a, b) for a, b in domain if a == x][:count])
    if len(nodes) != len(set(nodes)) or len(nodes) != len(powers):
        raise ArithmeticError("incomplete interpolation stencil")
    det = determinant([[a**i * b**j for i, j in powers] for a, b in nodes])
    if not det:
        raise ArithmeticError("singular interpolation stencil")
    return nodes, dict(domain=len(domain), rank=len(nodes), determinant=str(det))


def verify():
    wide, summary = minor(False)
    narrow, punctual = minor(True)
    pairs = set(product(narrow, wide)) | set(product(wide, narrow))
    for (a, b), (c, d) in pairs:
        for mode in ((a, c), (b, d), (a+b, c+d)):
            if not 0 < max(map(abs, mode)) < 5:
                raise ArithmeticError("zero or unretained mode")
    return dict(D=summary, D_star=punctual, visible_ordered_pairs=len(pairs))


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
