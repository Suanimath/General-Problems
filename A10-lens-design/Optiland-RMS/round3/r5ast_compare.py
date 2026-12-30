"""Cross-check intervals at K=0 against an independent Cartesian trace.
This finite test is a numerical diagnostic, not a substitution for an
interval covering the physical thickness range.
"""

import numpy as np, sys
from r5ast_module import Module, au, save
from r5ast_interval import pack, I, trace


def run(tag="r5ast_compare"):
    b = Module()
    indices = [(14, 0), (6, 2), (14, 2), (11, 1), (5, 0), (9, 2), (15, 0), (3, 1)]
    rays, dom, offset, slope, data = pack("f4n1", indices)
    c = np.asarray(data["c"])
    g = data["gap"]
    n = b.L[0, 1]
    records = []
    for ct in np.linspace(dom.lo, dom.hi, 19):
        y = np.array([ct / n, c[1], c[2] - c[1], g])
        cc, d = b.form(b.L, y)
        assert np.max(abs(cc - c)) < 1.0e-12 and abs(d[2] - data["t5"][0] - ct * data["t5"][1]) < 1.0e-11
        rep = b.direct(b.ids[3:5], y, False)
        model = au.System(rep)
        for i, (j, k) in enumerate(indices):
            r = data["aim"][i]["radial"]
            pu = np.array([[0.0], [0.5 * (r[0] + r[1])]])
            h, v, w, rows, wt = rays[i]
            x = I(ct)
            T = offset - slope * x
            path = [rows[0], (*rows[1][:3], T), *rows[2:]]
            try:
                H, V, W, P = trace(path, h + x * v / w, v, w)
                U = V / W
                a = model.trace(0.0, k, pu)[0][1, 0]
                sensor = model.z[-1]
                try:
                    model.z[-1] = sensor + 32.0
                    u = (model.trace(0.0, k, pu)[0][1, 0] - a) / 32.0
                finally:
                    model.z[-1] = sensor
            except (ArithmeticError, ValueError):
                continue
            e = max(0.0, H.lo - a, a - H.hi)
            ev = max(0.0, U.lo - u, u - U.hi)
            records.append((float(e), float(ev), float(H.hi - H.lo), float(U.hi - U.lo)))
    val = np.max(np.array(records), axis=0)
    print("K=0 check", len(records), val, flush=True)
    assert len(records) > 30 and val[0] < 1.0e-8 and val[1] < 1.0e-9
    save(
        tag,
        dict(
            rays=len(records),
            bounds=val.tolist(),
            metrics=["H_miss_mm", "U_miss", "H_width_mm", "U_width"],
        ),
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
