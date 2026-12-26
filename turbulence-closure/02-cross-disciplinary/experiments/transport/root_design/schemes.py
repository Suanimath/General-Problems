"""Dyadic recurrence coefficients. Newest sample first, unit leading rho."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Scheme:
    label: str
    D: int                  # denominators: D for A and C, 8*D for B
    C: tuple[int, ...]
    B: tuple[int, ...]

    def __post_init__(self):
        assert self.D > 0 and self.D & (self.D - 1) == 0
        assert len(self.B) == 1 + len(self.C)
        assert all(abs(j) < 2**24 for j in self.A + self.B + self.C)

    @property
    def A(self):
        return tuple(y - x for x, y in zip((-self.D, *self.C), (*self.C, 0), strict=True))

    @property
    def steps(self):
        return len(self.B)

    def arrays(self):
        import numpy as np
        return np.array(self.A) / self.D, np.array(self.B) / (8*self.D), np.array(self.C) / self.D


ORIGINAL = Scheme("original", 32, (4, 4, -21), (583, -707, 517, -33))
FOUR = Scheme("four", 2048, (288, 150, -1711), (37303, -45603, 35925, -1057))
SIX = Scheme("six", 512, (394, -239, -470, 346, -224),
             (9469, -17881, 21575, -11875, 4384, -32))
SCHEMES = (ORIGINAL, FOUR, SIX)
