"""Counterfactual: what changes if the F/C separation is deliberately reduced?
Both controls and stressed branches use identical positive geometry margins.
No independent focal shifts are applied to any scored ray.
"""

import numpy as np, json, time, sys
from pathlib import Path
from r5ast_module import Module, lens, save, assess, desc
from r5ast_trials import prescription, atomic, digest
from r5ast_continue import profile_step
from r5ast_support import mechanics


def run(src="r5ast_walk", tag="r5ast_trade", cases="0,2,3"):
    t = time.monotonic()
    mat = np.load("models/" + src + ".npz")
    b = Module()
    stamp = digest(["r5ast_continue.py", "r5ast_flux.cpp", "r5ast_trade.py", "models/" + src + ".npz"])
    fd = Path("runs/" + tag + "_parts")
    fd.mkdir(exist_ok=True)
    rows = []
    X = []
    for n in map(int, cases.split(",")):
        order = mat["order"]
        pick = np.flatnonzero((order[:, 0] == n) & (order[:, 1] == 6))[0]
        ref = np.flatnonzero((order[:, 0] == n) & (order[:, 1] == 7))[0]
        _, _, _, slot, cement = map(int, order[pick])
        I = mat["I"][pick]
        f = [lens(k, cement, slot) for k in [7, 13, 14]]
        for h in f:
            h.cfg[2:4] = 3.0e-6
            h.cfg[5] = 2.0e-6
        for j, goal in enumerate([None, 6.0, 4.0, 2.0, 0.0]):
            p = fd / ("%03d_%d.npz" % (n, j))
            if not p.exists():
                x = mat["x"][ref, 0, 0] if goal is None else mat["x"][pick, j - 1, 0]
                tr = []
                for h, (w, factor, it, reg) in zip(
                    f,
                    [(35.0, 0.22, 30, 0.00005), (230.0, 0.95, 36, 0.00001), (1800.0, 4.0, 31, 0.000001)],
                ):
                    y, d = profile_step(
                        h, x, np.ones(12), goal or 0.0, factor if goal is not None else 0.0, w, it, reg
                    )
                    tr.append(d)
                    x = y
                rep = prescription(b, x, cement, slot)
                checks = [assess(rep, nr, 4 * nr) for nr in (16, 32)]
                mech = mechanics(rep)
                direct = checks[-1]
                budget = np.mean(direct["energy_um2"], axis=0)
                assert abs(checks[0]["score"] - checks[1]["score"]) < 1.0e-10
                z = dict(
                    case=n,
                    material=desc(I),
                    slot=slot,
                    glue=cement,
                    goal=goal,
                    diagnostics=checks,
                    trail=tr,
                    mechanical=mech,
                    score=direct["score"],
                    rms_um=float(np.sqrt(direct["score"] * 625)),
                    terms=budget.tolist(),
                    FC=direct["blue_red_um"][-1],
                )
                atomic(p, sig=stamp, x=x, record=json.dumps(z))
            with np.load(p) as data:
                assert str(data["sig"]) == stamp
                z = json.loads(str(data["record"]))
                rows.append(z)
                X.append(data["x"])
            print(
                "trade",
                n,
                goal,
                z["FC"],
                z["rms_um"],
                z["mechanical"]["min_sep"],
                z["terms"],
                time.monotonic() - t,
                flush=True,
            )
    atomic("models/" + tag + ".npz", x=np.array(X), src=src, sig=stamp)
    save(tag, dict(src=src, rows=rows, sig=stamp, elapsed=time.monotonic() - t))


if __name__ == "__main__":
    run(*sys.argv[1:])
