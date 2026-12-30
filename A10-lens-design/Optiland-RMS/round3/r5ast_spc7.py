"""Virtual seventh-element host. Applying the two-surface dimension lift to
the same adjoint avoids a second optical model. Never outputs a 7-element score.
"""

import re
import numpy as np


def lift(raw):
    def mapint(t, table):
        return re.sub(
            r"(?<![eE][+-])(?<![\w.])\d+(?![\w.])",
            lambda m: str(table.get(int(m.group(0)), m.group(0))),
            t,
        )

    a, r = raw.split("// Mechanical inheritance", 1)
    b, tail = r.split('extern "C" void readwork', 1)
    # Protect field angles and exact accounting counters from dimension changes.
    assert a.count("==3?12:14") == 2 and a.count("for(int i=0;i<6;i++)") == 1
    a = a.replace("==3?12:14", "==3?12.:14").replace("for(int i=0;i<6;i++)", "for(int i=0;i<7;i++)")
    a = a.replace("cost[11]", "cost[c_adj]").replace("cost[12]", "cost[c_num]")
    a = mapint(
        a,
        {
            11: 13,
            12: 14,
            13: 15,
            18: 21,
            23: 27,
            24: 28,
            25: 29,
            26: 30,
            27: 31,
            28: 32,
            36: 42,
            37: 43,
            38: 44,
            39: 45,
            40: 46,
            42: 49,
            43: 50,
            44: 51,
            45: 52,
            46: 53,
            47: 54,
        },
    )
    a = a.replace("cost[c_adj]", "cost[11]").replace("cost[c_num]", "cost[12]")
    b = b.replace("cnt=30*N", "cnt=Kcount*N")
    b = mapint(b, {9: 11, 10: 12, 12: 14, 30: 36, 31: 37, 45: 52}).replace("cnt=Kcount*N", "cnt=30*N")
    assert "out[36]=" in b and "out+=37;" in b and "i==11?10." in b
    assert all(
        t in a
        for t in (
            "s[51]=scale",
            "i==13?0:z[i+14]",
            "s[27]=-A/C",
            "s[29+3*",
            "if(mode<6",
            "erry>1.e-18",
            "dim==50",
            "K=2*count+5",
            "count=N*15",
            "slack+46*j",
        )
    )
    return a + "// Mechanical inheritance" + b + 'extern "C" void readwork' + tail


class SevenHost:
    def __init__(self, slot, k):
        from r5ast_spc_cpu import Host, library

        old = Host(slot, k)
        self.mode = int(slot)
        self.N = N = old.N
        self.cfg = old.cfg
        self.nodes = old.nodes
        self.raw = np.zeros((52, 30 * N + 14))
        self.rad = np.zeros((14, 15 * N))
        self.slack = np.zeros((30, 46))
        self.T = np.zeros((30, 52))
        self.T[0, 0] = 1.0
        self.S = np.zeros(54)
        self.pred = np.empty((30, 30 * N + 5))
        self.out = np.empty((30, 30 * N + 14))
        self.inherit = np.empty((30, 37))
        self.lib = library(7)

    def __call__(self, x, R=26, it=4, *, pair=None, clock=None):
        assert R in (1, 26, 30) and x.shape == (50,) and x.flags.c_contiguous and x.dtype == float
        R = 30 if R != 1 else 1
        ptr = lambda a: a.ctypes.data
        a = self.raw
        if clock:
            clock.check()
        if R != 1:
            a.fill(0.0)
        rc = self.lib.q4raw(
            ptr(x),
            ptr(self.cfg),
            self.mode,
            ptr(self.nodes),
            self.N,
            it,
            R,
            ptr(a),
            ptr(self.T),
            ptr(self.slack),
            ptr(self.rad),
            ptr(self.S),
        )
        if clock:
            clock.check()
        if not rc:
            return None
        if R != 1:
            np.matmul(self.T[:R], a, out=self.out[:R])
            a = self.out
        self.lib.q4final(
            ptr(self.cfg),
            ptr(self.nodes),
            self.N,
            R,
            ptr(self.S),
            ptr(self.T),
            ptr(a),
            ptr(self.pred),
            ptr(self.slack),
        )
        if pair is None:
            return self.pred[:R], self.slack[:R]
        assert 0 <= pair <= 12
        self.lib.inherited(
            pair, R, self.N, *(q.ctypes.data for q in (self.cfg, self.S, self.T, a, self.inherit))
        )
        return self.pred[:R], self.inherit[:R]
