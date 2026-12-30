"""Direct radicands versus separated binomial moments on identical material/curvature grids."""

import sys, time
import numpy as np
from r5ast_spc5 import Clock, read, write, qc, insert, Five
from r5ast_spc_kkt import Bad
from r5ast_spc_select import calibrated
from r5ast_spc_phase import price
from r5ast_spc_astig import bundle


def audit(src, tag):
    a = next(r["anchor"] for r in read(src)["trials"] if r.get("anchor", {}).get("strict"))
    q = Five.load(a["q"])
    G = qc.G[qc.catalogue]
    d = G * G - 1
    mid = np.sqrt(d.min() * d.max())
    rho = float((d.max() - mid) / (d.max() + mid))
    J = 2
    while rho**J > 1.0e-16 and J < 65:
        J += 1
    print("spectral spread", rho, J)
    rows = []
    clock = Clock(120)
    for k in range(0, 2 * len(q.ids) + 1, 2):
        C = insert(q, k, 0.5, q.ids[0])
        try:
            b, (ray, gam, unit) = calibrated(C, a, clock)
        except Bad:
            continue
        B = bundle(C, a, clock, b)
        grid = np.linspace(-0.16, 0.16, 33)
        for label, H, g in [("kkt", ray, gam), ("astig", B[0], B[1])]:
            t0 = time.process_time()
            trial = price(H, grid, G, g)[0]
            fast = time.process_time() - t0
            t0 = time.process_time()
            ref = np.column_stack([price(H, grid, G[i : i + 50], g)[0] for i in range(0, len(G), 50)])
            direct = time.process_time() - t0
            mask = np.isfinite(ref)
            assert np.array_equal(mask, np.isfinite(trial))
            e = abs(trial[mask] - ref[mask])
            eta = e / np.maximum(1.0, abs(ref[mask]))
            v = dict(
                k=k,
                label=label,
                fast=fast,
                direct=direct,
                finite=int(mask.sum()),
                abs=float(e.max()),
                rel=float(eta.max()),
                different_signs=int((np.signbit(ref[mask]) != np.signbit(trial[mask])).sum()),
            )
            print(k, label, v)
            rows.append(v)
    write(tag, dict(src=src, clock=clock.report(), rho=rho, J=J, rows=rows))


if __name__ == "__main__":
    audit(*sys.argv[1:])
