"""Larger forcing is an extrapolation. Check roots in the lab frame as well."""
import csv
from pathlib import Path

import numpy as np

from trajectory import System
from waves import frequencies

LARGE = (1/64, 1/16, 1/4, 1/2, 1., 2.)
MODELS = ("Q80", "Q160", "Q320", "Q640", "low", "NGM4", "NGM6", "plus",
          "minus", "G17", "A1", "static", "midpoint")
FILTER = np.exp(-2*np.array([5, 10])/25)/[5, 10]


def shell(v):
    return FILTER*np.abs(v[:2])**2


def write_csv(path, rows):
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(folder):
    roots, rows, snapshots, checks, timeseries = {}, [], [], [], []
    systems = {name: System(name) for name in MODELS}
    for j in ("0", "1", "2", "3"):
        w = float(frequencies()[j])
        last = dict.fromkeys(MODELS)
        for e in LARGE:
            batch = {}
            for name, sys in systems.items():
                u, info = sys.branch(e, w, last[name])
                if info["accepted"]:
                    last[name] = u
                    roots[j, e, name] = u
                batch[name] = (u, info)
            reference = roots.get((j, e, "Q640"))
            for name, (u, info) in batch.items():
                common = dict(j=j, eps=e, model=name)
                y = shell(u)
                dy = y-shell(reference) if reference is not None and info["accepted"] else [np.nan]*2
                rows.append(dict(**common, **info, y5=y[0], y10=y[1], err5=abs(dy[0]),
                                 err_pair=np.linalg.norm(dy)))
                for (m, n), z in zip(systems[name].keys, u):
                    snapshots.append(dict(**common, m=m, n=n, re=z.real, im=z.imag))
    write_csv(folder/"large.csv", rows)
    write_csv(folder/"large_states.csv", snapshots)

    # Test the non-weak cases and an in-domain point independently of the root solver.
    scenarios = [("1", 1/256), ("1", .5)] + [(str(j), 2.) for j in range(4)]
    for j, e in scenarios:
        w = float(frequencies()[j])
        # Extra long-window checks and Q640 checks were added after the first run.
        names = ("Q320", "A1", "minus", "Q640") if e == 2. else ("Q320", "A1", "minus")
        for name in names:
            sys = systems[name]
            if e == 1/256:
                u, info = sys.branch(e, w)
                if not info["accepted"]:
                    raise RuntimeError(str(info))
            else:
                u = roots[j, e, name]
            runs = [(84., 2e-13)] if name == "Q640" else [(84., 1e-11), (84., 2e-13)]
            if name == "minus" and e == 2. and j in ("2", "3"):
                runs.append((126., 2e-13))
            for end, tol in runs:
                traj, calls = sys.integrate(e, w, tol, end=end)
                yavg = FILTER*np.trapezoid(abs(traj[:2])**2, dx=1/(traj.shape[1]-1), axis=1)
                common = dict(j=j, eps=e, model=name, end=end, rtol=tol)
                checks.append(dict(**common, calls=calls, y5=yavg[0], y10=yavg[1],
                                   y5_gap=abs(yavg[0]-shell(u)[0]),
                                   pair_gap=np.linalg.norm(yavg-shell(u)),
                                   max_mode_gap=np.max(abs(traj-u[:, None]))))
                for t, z in enumerate(traj.T):
                    timeseries.append(dict(**common, sample=t, pre=z[0].real, pim=z[0].imag,
                                           rre=z[1].real, rim=z[1].imag))
    write_csv(folder/"time.csv", checks)
    write_csv(folder/"time_states.csv", timeseries)


if __name__ == "__main__":
    output = Path(__file__).resolve().parent/"data"
    output.mkdir(exist_ok=True)
    run(output)
