"""Recompute the two reference trajectories with the frozen DNS kernel, serially."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import platform
import resource
import shutil
import sys
from time import perf_counter, process_time
from types import SimpleNamespace

import h5py
import numpy as np
import scipy
from scipy import fft

HERE = Path(__file__).resolve().parent
FRAMES = (0, 9, 19)
COUNTS = (4000, 2000)
TIMES = np.arange(6)/20
NU, DRAG = 1/20000, .1


def file_sha(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def byte_sha(array):
    return sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def manifest(which):
    return {Path(f).name: h for h, f in (line.split() for line in
            (HERE/(which+".sha256")).read_text().splitlines())}


def verify_sources():
    for name, digest in manifest("sources").items():
        if file_sha(HERE.parent/"rollout"/name) != digest:
            raise RuntimeError(f"Frozen source changed: {name}")


def setup(scratch):
    # Copy only these exact, verified files. native.py builds relative to __file__.
    if any((scratch/root).exists() for root in ("native.py", "native_dns.c")):
        for name in ("native.py", "native_dns.c"):
            if file_sha(scratch/name) != manifest("sources")[name]:
                raise ValueError("Mismatched executable sources in scratch")
    else:
        for name in ("native.py", "native_dns.c"):
            shutil.copyfile(HERE.parent/"rollout"/name, scratch/name)
    sys.path.insert(0, str(scratch))
    from native import Native
    return Native


def project(w, n=128):
    h = n//2
    v = np.zeros((n, h+1), dtype=np.complex128)
    v[:h, :h] = w[:h, :h]
    v[-h+1:, :h] = w[-h+1:, :h]
    v[0, 0] = 0
    if n == 128:
        q, _ = geometry(n)
        v *= np.exp(-(4*np.pi/n)**2*q/24)
    return v


def geometry(n):
    k = np.arange(n)
    ky = np.where(k < n//2, k, k-n)
    q = ky[:, None].astype(float)**2 + k[None, :n//2+1]**2
    return q, np.where(k[None, :n//2+1] == 0, 1., 2.)


def shells(w):
    """[energy, enstrophy] for all rounded radii, including zero and corners."""
    q, count = geometry(len(w))
    shells = np.rint(np.sqrt(q)).astype(int)
    z = .5*count*np.abs(w)**2
    iq = np.divide(1., q, out=np.zeros_like(q), where=q > 0)
    return np.stack([np.bincount(shells.ravel(), x.ravel()) for x in (z*iq, z)])


def grid(n):
    force = np.zeros((n, n//2+1), dtype=complex)
    force[0, 4] = -2
    return SimpleNamespace(n=n, shape=force.shape, nu=NU, drag=DRAG, force=force)


def direct_test(Native):
    """Explicitly sum non-wrapping Fourier triads in a small square Galerkin box."""
    n = 16
    i = np.arange(1-n//2, n//2)
    x, y = (z.ravel() for z in np.meshgrid(i, i))
    q = x*x+y*y
    tx, ty = x[:, None]+x, y[:, None]+y
    good = (np.maximum(abs(tx), abs(ty)) < n//2) & (q[:, None] != 0)
    factor = ((y[:, None]*x-x[:, None]*y)/np.maximum(1, q[:, None]))[good]
    force = -2.*((np.abs(x) == 4) & (y == 0))
    initial = np.random.default_rng(2718).standard_normal((n, n))
    checks = {}
    for steps in COUNTS:
        h = .25/steps
        kernel = Native(grid(n), h)
        w = project(fft.rfft2(initial, norm="forward"), n)
        full = fft.fft2(initial, norm="forward")[y, x]
        full[q == 0] = 0.
        prev = None
        err = [0., 0., 0.]
        for j in range(4):
            sums = np.zeros((n, n), complex)
            np.add.at(sums, (ty[good], tx[good]), factor*(full[:, None]*full)[good])
            adv = sums[y, x]
            rhs = adv if prev is None else 1.5*adv-.5*prev
            prev = adv
            full = ((1-.5*h*NU*q)*full+h*(rhs+force))/(1+h*(DRAG+.5*NU*q))
            result, _, current, _ = kernel.advance(w)
            ix = (y[x >= 0], x[x >= 0])
            err[0] = max(err[0], float(np.max(abs(current[ix]-adv[x >= 0]))))
            err[1] = max(err[1], float(np.max(abs(result[ix]-full[x >= 0]))))
            z = .5*abs(full)**2
            spectra = shells(result)
            bins = np.rint(np.sqrt(q)).astype(int)
            expected = np.array([np.bincount(bins, values, minlength=spectra.shape[1])
                                for values in (z/np.maximum(1, q), z)])
            err[2] = max(err[2], float(np.max(abs(spectra-expected))))
            if j == 2:
                restart = Native(grid(n), h)
                restart.advance(w)
            if j == 3:
                np.testing.assert_array_equal(restart.advance(w)[0], result)
            w = result
        if max(err) > 5e-14:
            raise ArithmeticError(f"Small-grid validation failed {err}")
        checks[steps] = dict(zip(("rhs_inf", "state_inf", "shell_inf"), err))
    return checks


def initial(path):
    expected = manifest("inputs")
    if file_sha(path) != expected["Case1-test.mat"]:
        raise ValueError("Unexpected input file")
    raw = np.empty((len(FRAMES), 1024, 1024))
    with h5py.File(path, "r") as data:
        a = data["Omega"]
        if a.shape != (1024, 1024, 20) or a.dtype != np.float64:
            raise ValueError("Unexpected dataset")
        for start in range(0, 1024, 32):
            slab = a[:, start:start+32, :]
            raw[:, start:start+32] = slab[:, :, list(FRAMES)].transpose(2, 1, 0)
    out = {}
    for f, v in zip(FRAMES, raw):
        if byte_sha(v) != expected[f"frame_{f:02}"]:
            raise ValueError("Initial frame or axis changed")
        w = project(fft.rfft2(v, norm="forward", workers=1), 1024)
        out[f] = w
        print(f"frame {f:02} w0={byte_sha(w)} projected={byte_sha(project(w))}", flush=True)
    return out


def atomic(path, **data):
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as handle:
        np.savez(handle, **data)
    tmp.replace(path)


def run(Native, scratch, frame, w, steps):
    tag = f"frame_{frame:02}_{steps}"
    output = scratch/(tag+".npz")
    checkpoint = scratch/(tag+".checkpoint")
    dt = .25/steps
    identity = (file_sha(Path(__file__)), byte_sha(w), str(frame), str(steps))
    if output.exists():
        with np.load(output, allow_pickle=False) as saved:
            if tuple(saved["identity"]) != identity:
                raise ValueError("Changed data or code in output")
        print(tag, "already complete", flush=True)
        return
    solver = Native(grid(1024), dt)
    fields = [project(w)]
    start, cpu, wall, peak = 0, 0., 0., 0.
    if checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as saved:
            if tuple(saved["identity"]) != identity:
                raise ValueError("Changed data or code in checkpoint")
            fields = list(saved["fields"])
            solver.advance(saved["previous"])
            w = saved["current"]
            start = int(saved["start"])
            cpu, wall, peak = (float(saved[key]) for key in ("cpu", "wall", "peak"))
    first = shells(fields[0]).sum(axis=1)
    print(f"Starting {tag}, step {start}", flush=True)
    t0, c0 = perf_counter(), process_time()
    for step in range(start+1, steps+1):
        after = solver.advance(w)[0]
        p = np.max(np.abs(after))
        if not np.isfinite(p) or p > 1e4:
            raise ArithmeticError(f"Peak exceeded limit in {tag}, step {step}")
        peak = max(peak, float(p))
        if step % (steps//5) == 0:
            fields.append(project(after))
            if (shells(fields[-1]).sum(axis=1) > 100*first).any():
                raise ArithmeticError(f"Energy or enstrophy above limit: {tag} {step}")
            cpu += process_time()-c0
            wall += perf_counter()-t0
            record = dict(identity=identity, start=step, fields=np.array(fields),
                          cpu=cpu, wall=wall, peak=peak)
            if step != steps:
                atomic(checkpoint, **record, current=after, previous=w)
            else:
                atomic(output, **record, spectra=np.stack([shells(v) for v in fields]))
                checkpoint.unlink(missing_ok=True)
            print(f"{tag} step {step} CPU {cpu:.2f}s wall {wall:.2f}s "
                  f"RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss} KiB "
                  f"w={byte_sha(fields[-1])}", flush=True)
            t0, c0 = perf_counter(), process_time()
        w = after


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scratch", type=Path, help="dedicated scratch directory outside the repo")
    p.add_argument("--case1", type=Path, help="omit for small-grid numerical verification only")
    args = p.parse_args()
    verify_sources()
    scratch = args.scratch.resolve()
    if scratch.is_relative_to(HERE.parents[3]):
        p.error("Use an external scratch directory")
    scratch.mkdir(mode=0o700, exist_ok=True, parents=True)
    Native = setup(scratch)
    meta = {"python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "h5py": h5py.__version__,
            "cpu": sorted(os.sched_getaffinity(0)), "nice": os.nice(0),
            "small_grid": direct_test(Native),
            "plan": file_sha(HERE/"PLAN.md"), "driver": file_sha(Path(__file__))}
    print(json.dumps(meta), flush=True)
    (scratch/"preflight.json").write_text(json.dumps(meta, indent=2)+"\n")
    if args.case1:
        if len(meta["cpu"]) != 1:
            p.error("Pin the process to one CPU")
        start = initial(args.case1)
        for steps in COUNTS:
            for frame in FRAMES:
                run(Native, scratch, frame, start[frame], steps)


if __name__ == "__main__":
    main()
