"""Direct six-element anchor and virtual 7th-element validation."""

import numpy as np, sys
from r5ast_spc5 import Five, insert, physical, write, qc, host, Clock
from r5ast_spc_cpu import library
from r5ast_spc_kkt import Bad, anchor, scan, verify


def six(key):
    x, I, d = qc.baseline(key)
    return Five(np.r_[x[:23], x[24]], I, d["slot"] - 6)


def six_x(q):
    assert len(q.ids) == 6
    return np.r_[q.z[:23], 5.0, q.z[-1], qc.h[q.ids].ravel()]


def test(key, clock):
    q = six(key)
    X = six_x(q)
    old = host(q.face + 6, 7)
    Y, S = old(X, 26, 5, clock=clock)
    Y = Y.copy()
    S = S[:, np.r_[0:36, 38]].copy()
    P = physical(X)
    err = []
    for k in range(13):
        C = insert(q, k, 0.48, q.ids[2])
        t = C.val(C.x, 7, 5, True, clock)
        if t is None:
            t = C.val(C.withcurv(C.x[max(0, k - 1)]), 7, 5, True, clock)
        if t is None:
            print("no probe", k)
            continue
        y, s = t
        z = C.remove(C.x)
        assert np.array_equal(z.ids, q.ids) and z.face == q.face and max(abs(z.z - q.z)) < 1.0e-11
        errors = [
            max(abs(y[0] - Y[0])),
            max(abs(s[0] - S[0])),
            abs(C.M @ y[1:] - P @ Y[1:]).max(),
            abs(C.M @ s[1:] - P @ S[1:]).max(),
        ]
        print("identity", k, errors)
        err.append([k, *errors])
        assert max(errors) < 3.0e-7
    return err


def probe(tag, key="f4n1", level="7"):
    library(7)
    clock = Clock(120)
    checks = test(key, clock)
    q = six(key)
    a = anchor(q, clock, int(level), True)
    print("strict", a["strict"], a["kkt"], a["rms_um"], a["ac"], a["eig"][:4])
    row = dict(anchor=a, j=4, scan=[])
    write(tag, dict(key=key, checks=checks, trials=[row], clock=clock.report()))
    if a["strict"]:
        q = Five.load(a["q"])
        for k in (0, 1, 3, 6, 7, 8, 9, 10, 12):
            C = insert(q, k, 0.5, q.ids[2])
            v = scan(C, a, clock)
            print("roots", k, v["valid"], [(r["b"], r["simple"]) for r in v["roots"]])
            for r in v["roots"][:1]:
                try:
                    r["verify"] = verify(C, a, r["b"], clock)
                except Bad:
                    pass
            row["scan"].append(dict(k=k, **v))
            write(tag, dict(key=key, checks=checks, trials=[row], clock=clock.report()))
    print(clock.report())


if __name__ == "__main__":
    probe(*sys.argv[1:])
