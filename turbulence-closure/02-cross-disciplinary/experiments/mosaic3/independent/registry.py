"""Round three: independent schedules, transform charges and Fourier setup costs."""
import math
import numpy as np
from bridge import previous

second = previous("contract")
require = second.require
RANDOM = 202612263
OLD = ("rk4", "etd2", "etd2_wide")
TWIN = second.TWIN
PRIMARY = "octagon"
REPEAT = (*OLD, "diagonal", "outer", "wide_grid")
METHODS = {m: second.METHODS[m] for m in REPEAT}
METHODS["fourier"] = {"label": "fourier"}
SHAPES = dict(octagon={}, oct_safe=dict(cap=.14), oct_symmetric=dict(cap=.14, mapping="symmetric"),
              oct_plus=dict(rule="biased"), oct_exact=dict(rule="exact"), oct_wide=dict(scheme="wide"),
              oct_15=dict(side=15), oct_14=dict(side=14), oct_tail=dict(loss=2.),
              spin=dict(support="disk"), spin15=dict(side=15, support="disk"),
              spin_exact=dict(support="disk", rule="exact"))
STANDARD = dict(second.DEFAULT, side=16, support="octagon")
METHODS.update({m: dict(label=m, **(STANDARD | changed)) for m, changed in SHAPES.items()})
require(len(METHODS) == 19, "invalid third-round roster")


def stages(m, steps):
    if m == "fourier":
        return 2*steps
    if m in SHAPES:
        half = 2*steps
        start = min(half, 4)
        return 8*start+(half-start)*(2 if METHODS[m]["rule"] == "exact" else 1)
    return second.stages(m, steps)


def fourier_full(n):
    steps, frames = 25*n//4, 4
    return 10*steps+1+frames+2*(3+3*frames)


def nominal(m, n):
    if m == "fourier":
        s = 25*n//4
        return 2*s, n, 10*s, fourier_full(n)
    if m in SHAPES:
        size = n*METHODS[m]["side"]//16
        rhs = stages(m, 25*n//4)
        cost = 4*rhs*(size/n)**2*(math.log2(size)/math.log2(n))
        return rhs, size, cost, cost+10
    return second.nominal(m, n)


def mask(m, n, i, j):
    """Including the separately retained mean. Use exact inequalities on integer modes."""
    size = nominal(m, n)[1]
    square = 2*np.maximum(abs(i), abs(j)) < min(size, n)
    if METHODS[m]["support"] == "octagon":
        return square & (3*(abs(i)+abs(j)) < 2*size)
    return square & (9*(i*i+j*j) < 2*size**2)
