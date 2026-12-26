"""One common rollout. Use --dns-dir pointing to the Case 1 training file's folder."""
import os
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
import argparse
import csv
import json
from pathlib import Path
import resource
from time import perf_counter, process_time

import numpy as np
from solver import Grid, Stepper, initial, inv, LES

HERE = Path(__file__).resolve().parent
OUT = HERE/"data"
CACHE = HERE/"tmp"


def save_rows(path, values):
    if not values:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=values[0], lineterminator="\n")
        w.writeheader()
        w.writerows(values)


def shells(g, w):
    z = .5*g.sqweights*np.abs(w)**2
    return tuple(np.bincount(g.bins.ravel(), t.ravel()) for t in (z*g.iq, z))


def diagnostics(g, w, dt):
    e, z = shells(g, w)
    omega = inv(w)
    std = np.sqrt(2*z.sum())
    v = inv(1j*w*g.iq*np.stack(np.broadcast_arrays(g.y, -g.x)))
    speed = np.max(np.abs(v[0])+np.abs(v[1]))
    stats = dict(energy=e.sum(), enstrophy=z.sum(), z_hi=z[33:].sum()/z.sum(),
                 e_hi=e[33:].sum()/e.sum(), max_abs=np.max(abs(omega)),
                 tail3=np.mean(abs(omega)>3*std), flatness=np.mean((omega/std)**4),
                 cfl=dt*g.n*speed/(2*np.pi))
    return stats, {**{f"E{i}": x for i, x in enumerate(e)},
                   **{f"Z{i}": x for i, x in enumerate(z)}}


def budget(g, old, result, dt):
    """Exact per-step identity evaluated only on logged steps."""
    new, nonlinear, resolved, sgs = result
    mid = .5*(new+old)
    rate = (new-old)/dt
    remainder = rate-nonlinear-g.force+g.drag*new+g.nu*g.q*mid
    values = dict(native_E=.5*g.dot(new*g.iq, new), native_Z=.5*g.dot(new, new))
    for name, mult in (("E", g.iq), ("Z", 1)):
        a = old*mult
        b = mid*mult
        values.update({name+"_resolved": g.dot(a, resolved),
                       name+"_sgs": 0. if sgs is None else g.dot(a, sgs),
                       name+"_dt": g.dot(b, rate), name+"_nl_step": g.dot(b, nonlinear),
                       name+"_injection": g.dot(b, g.force),
                       name+"_drag": g.drag*g.dot(b, new),
                       name+"_visc": g.nu*g.dot(b, mid*g.q), name+"_defect": g.dot(b, remainder)})
    return values


def integrate(raw, label, method, n=LES, dt=5e-4, end=5., scheme="E1",
              backend="fftw", stride=.05):
    is_ref = method == "dns"
    assert n == LES or is_ref
    g = Grid(n, filtered=not is_ref, backend=backend)
    target = Grid(LES)
    w = g.project(raw)
    if backend in ("native", "measure"):
        from native import Native
        assert is_ref
        solver = Native(g, dt, measure=backend == "measure")
    else:
        solver = Stepper(g, method, dt, scheme)
    nsteps = round(end/dt)
    gap = round(stride/dt)
    assert np.isclose(gap*dt, stride) and np.isclose(nsteps*dt, end)
    assert nsteps % gap == 0
    base = target.project(w) if is_ref else w
    origin, spectrum = diagnostics(target, base, dt)
    first = {"step": 0, "t": 0., **origin}
    history, spectra, stored = [], [dict(step=0, t=0., **spectrum)], [base]
    # Warm transforms and allocate working memory without changing the step history.
    if hasattr(solver, "op"):
        solver.op(w)
        if method in ("ring1", "band"):
            ring = solver.op.ring
            ring.steps = ring.triggers = ring.caps = 0
            ring.max_excess = 0.
    failed = None
    constraints = []
    cpu = wall = 0.
    begin = perf_counter()
    print(f"{label}: {nsteps} steps, dt={dt}, n={n}, backend={backend}", flush=True)
    for i in range(1, nsteps+1):
        t0, c0 = perf_counter(), process_time()
        ans = solver.advance(w)
        cpu += process_time()-c0
        wall += perf_counter()-t0
        wp = ans[0]
        peak = np.max(abs(wp))
        if not np.isfinite(peak) or peak > 1e4:
            failed = f"spectral peak {peak} at step {i}"
            break
        if i % gap == 0:
            filtered = target.project(wp) if is_ref else wp
            diag, spectrum = diagnostics(target, filtered, dt)
            b = budget(g, w, ans, dt)
            if method in ("ring1", "band"):
                constraints.append(dict(input_step=i-1, input_t=(i-1)*dt, **ring.last))
            if not history:
                history.append(dict(**first, **{k: "" for k in b}, cpu=0., wall=0.))
            history.append(dict(step=i, t=i*dt, **diag, **b, cpu=cpu, wall=wall))
            spectra.append(dict(step=i, t=i*dt, **spectrum))
            if i*dt <= .5+1e-13:
                stored.append(filtered)
            if diag["energy"] > 100*origin["energy"] or diag["enstrophy"] > 100*origin["enstrophy"]:
                failed = f"energy or enstrophy exceeded limit at step {i}"
                break
        if i % max(1, nsteps//5) == 0:
            print(f"{label}: step {i}, cpu/step={cpu/i:.6g}s, t={i*dt:.4f}", flush=True)
        w = wp
    meta = dict(label=label, n=n, dt=dt, end=end, steps=nsteps, attempted=i, method=method,
                stride=stride, scheme=scheme, backend=backend, status=failed or "complete",
                cpu=cpu, wall=wall, cpu_step=cpu/i, wall_step=wall/i,
                total_wall=perf_counter()-begin, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    if method in ("ring1", "band"):
        meta.update(checked=ring.steps, triggers=ring.triggers,
                    capped=ring.caps, max_moment_excess=ring.max_excess)
        save_rows(OUT/(label+"_constraints.csv"), constraints)
    save_rows(OUT/(label+"_history.csv"), history)
    save_rows(OUT/(label+"_spectra.csv"), spectra)
    np.savez(CACHE/(label+".npz"), fields=np.asarray(stored))
    (OUT/(label+".json")).write_text(json.dumps(meta, indent=2)+"\n")
    print(json.dumps(meta), flush=True)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dns-dir", required=True)
    parser.add_argument("--method", nargs="+", default=["bare", "visible", "ngm4", "ngm6"])
    parser.add_argument("--n", type=int, default=LES)
    parser.add_argument("--dt", type=float, default=.0005)
    parser.add_argument("--end", type=float, default=5.)
    parser.add_argument("--stride", type=float, default=.05)
    parser.add_argument("--scheme", choices=("E1", "AB2"), default="E1")
    parser.add_argument("--backend", choices=("fftw", "scipy", "native", "measure"), default="fftw")
    parser.add_argument("--tag", default="main")
    args = parser.parse_args()
    start = initial(args.dns_dir)
    for model in args.method:
        integrate(start, model+"_"+args.tag, model, args.n, args.dt, args.end,
                  args.scheme, args.backend, args.stride)
