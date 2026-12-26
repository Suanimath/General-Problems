"""Dyadic coefficients, most-recent time first, per internal (half) step."""
from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import accumulate


@dataclass(frozen=True)
class Taps:
    anum: tuple
    aden: int
    bnum: tuple
    bden: int
    w: int

    def __post_init__(self):
        assert len(self.anum) == len(self.bnum) and sum(self.anum) == self.aden
        assert all(d > 0 and d & (d-1) == 0 for d in (self.aden, self.bden))
        for arr in self.exact():
            assert all(Q.from_float(float(x)) == x and abs(x.numerator) < 2**24 for x in arr)

    @property
    def steps(self):
        return len(self.anum)

    @property
    def cnum(self):
        return tuple(n-self.aden for n in accumulate(self.anum[:-1]))

    def exact(self):
        return tuple(tuple(Q(u,d) for u in a) for a,d in
                     ((self.anum, self.aden), (self.bnum, self.bden), (self.cnum, self.aden)))

    def floats(self):
        """Returns (A, B, C). For transposed increments use B and C only."""
        return tuple(tuple(map(float, coeff)) for coeff in self.exact())


CANCEL = Taps((44, 233, -212, -14, 205), 256,
              (4622, -921, -1087, 4293, -163), 2048, 1)
DOUBLE6 = Taps((-74, 1377, -22, -1162, 159, 746), 1024,
               (15994, 7487, -17093, 6395, 14047, -934), 8192, 2)
TRIPLE7 = Taps((-747, 1558, 1250, -1168, -1150, 599, 682), 1024,
               (14804, 19795, -14399, -15089, 17017, 11554, -1162), 8192, 3)
LOW9 = Taps((1176, 1728, -910, -894, 617, 462, 75, 292, -498), 2048,
            (32056, -4925, -28936, 28958, -984, -1825, 6992, -11960, 1120), 16384, 2)
METHODS = dict(cancel=CANCEL, double6=DOUBLE6, triple7=TRIPLE7, low9=LOW9)
