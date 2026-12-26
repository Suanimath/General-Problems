"""Post hoc long-time check at fixed step, reusing the locked rollout operators.

Written outputs contain only diagnostics, shell spectra and digests. The original
file and the short forecast results are not used during time stepping.
"""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter, process_time
import sys

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
HERE = Path(__file__).resolve().parent
ROLLOUT = HERE.parent/"rollout"
sys.path.insert(0, str(ROLLOUT))

import h5py
import numpy as np
from holdout import EXPECTED, array_hash, fail_reason, publish, sha
from run import diagnostics, budget, shells
from solver import Grid, Stepper, truncate, ft, LES

METHODS = ("ngm4", "ngm6", "visible", "band")
FRAMES = (0, 9, 19)
STEPS = 100000
GAP = 500
DT = 0.0005


def states(path):
    if sha(path) != EXPECTED:
        raise ValueError("unexpected Case 1 test file")
    g = Grid(LES)
    with h5py.File(path, "r") as h:
        data = h["Omega"][:]
    assert data.shape == (1024, 1024, 20) and data.dtype == np.float64
    for frame in range(20):
        s = truncate(ft(np.ascontiguousarray(data[:, :, frame].T)), 1024)
        s[0, 0] = 0
        yield frame, g.project(s)


def setup(folder, dest):
    refs, spectra, inputs = [], [], {}
    g = Grid(LES)
    for j, w in states(folder/"Case1-test.mat"):
        spectra.append(shells(g, w))
        refs.append(dict(frame=j, field_id=array_hash(w), **diagnostics(g, w, DT)[0]))
        if j in FRAMES:
            inputs[j] = w
    np.savez_compressed(dest/"initial.npz", spectra=np.array(spectra))
    publish(dest/"initial.json", dict(sources=EXPECTED, filtered=refs))
    return inputs


def integrate(w0, name, frame, out, steps=STEPS):
    if not steps or steps % GAP:
        raise ValueError("unpaired output window")
    start = perf_counter()
    g = Grid(LES, backend="fftw")
    w = w0.copy()
    st = Stepper(g, name, DT, "E1")
    st.op(w)
    if name == "band":
        ring = st.op.ring
        ring.steps = ring.caps = ring.triggers = 0
        ring.max_excess = 0.
    log, shells_log = [], []
    cpu = wall = 0.
    peak = np.max(abs(w))

    def sample(j, state, b=None):
        desc, _ = diagnostics(g, state, DT)
        item = dict(step=j, t=j*DT, filtered=desc, budget=b, field_id=array_hash(state))
        log.append(item)
        shells_log.append(shells(g, state))
        return item

    sample(0, w)
    print(f"start {frame:02d} {name}", flush=True)
    for i in range(1, steps+1):
        t, c = perf_counter(), process_time()
        ans = st.advance(w)
        cpu += process_time()-c
        wall += perf_counter()-t
        new = ans[0]
        failure = fail_reason(new, log[0])
        if failure:
            break
        peak = max(peak, np.max(abs(new)))
        if not i % GAP:
            item = sample(i, new, budget(g, w, ans, DT))
            failure = fail_reason(new, log[0], item)
            if failure:
                break
            if not i % 10000:
                print(f"{frame:02d} {name} {i}/{steps}  "
                      f"E={item['filtered']['energy']:.5g} Z={item['filtered']['enstrophy']:.5g}  "
                      f"cpu={cpu:.1f}s wall={wall:.1f}s", flush=True)
        w = new
    diag = dict(method=name, frame=frame, dt=DT, gap=GAP, steps=steps, attempted=i,
                status=failure or "complete", max_good_peak=peak, cpu_s=cpu, wall_s=wall,
                job_s=perf_counter()-start, trace=log)
    if name == "band":
        diag.update(checked=ring.steps, triggers=ring.triggers, mu_capped=ring.caps,
                    guard_excess=ring.max_excess)
    np.savez_compressed(out.with_suffix(".npz"), spectra=np.array(shells_log))
    diag["spectra_sha256"] = sha(out.with_suffix(".npz"))
    publish(out.with_suffix(".json"), diag)
    print(frame, name, diag["status"], flush=True)
    return diag


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dns", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cpu", type=int)
    args = p.parse_args()
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    args.out.mkdir(parents=True, exist_ok=True)
    inputs = setup(args.dns, args.out)
    for k, j in enumerate(FRAMES):
        for model in METHODS[k:]+METHODS[:k]:
            path = args.out/f"{j:02d}-{model}"
            if path.with_suffix(".json").exists():
                meta = json.loads(path.with_suffix(".json").read_text())
                if (meta["steps"] != STEPS or meta["dt"] != DT or
                        meta["trace"][0]["field_id"] != array_hash(inputs[j]) or
                        meta["spectra_sha256"] != sha(path.with_suffix(".npz"))):
                    raise RuntimeError(f"inconsistent existing trajectory {path}")
                continue
            integrate(inputs[j], model, j, path)


if __name__ == "__main__":
    main()
