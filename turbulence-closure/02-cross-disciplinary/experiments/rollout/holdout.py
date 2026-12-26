"""Frozen paired rollout for Case 1, approved after the faac7e4 protocol freeze.

Each process is one single-threaded lane. DNS scratch checkpoints are replaced
atomically every 400 steps. Published results never contain entire flow fields.
"""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import hashlib
import json
from pathlib import Path
import platform
import resource
from time import perf_counter, process_time

import h5py
import numpy as np
import scipy

from budget_run import cost
from native import Native
from run import HERE, CACHE, budget, diagnostics, shells
from solver import Grid, LES, Stepper, ft, truncate

OUT = HERE/"holdout"
TMP = CACHE/"holdout"
EXPECTED = "fc4a690c1b92ab1cd8fb7d3caa48a3949ebdb3f39fd44f43670326c88f442ffe"
HORIZON = .25
REF_STEPS = 2000
WORK = {"ngm4": 690, "ngm6": 500, "visible": 1250, "band": 615}
SOURCES = ("HOLDOUT_PLAN.md", "solver.py", "ring.py", "native_dns.c",
           "native.py", "fastfft.py", "run.py", "budget_run.py", "holdout.py")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def array_hash(v):
    return hashlib.sha256(np.ascontiguousarray(v).view(np.uint8)).hexdigest()


def encode(obj):
    def scalar(x):
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x))
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False,
                      default=scalar)+"\n"


def atomic(path, writer):
    tmp = path.with_name(path.name+f".{os.getpid()}.partial")
    with tmp.open("wb") as f:
        writer(f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def publish(path, obj):
    payload = encode(obj).encode()
    atomic(path, lambda f: f.write(payload))


def load(path):
    return json.loads(path.read_text())


def input_frame(path, frame):
    if path.name != "Case1-test.mat" or not 0 <= frame < 20:
        raise ValueError("expected Case 1 test frames 0 to 19")
    raw = np.empty((1024, 1024))
    with h5py.File(path, "r") as h:
        data = h["Omega"]
        if data.shape != (1024, 1024, 20) or data.dtype != np.float64:
            raise ValueError("input dimensions or precision changed")
        for j in range(0, 1024, 32):
            raw[j:j+32] = data[:, j:j+32, frame].T
    if not np.isfinite(raw).all():
        raise ValueError("non-finite initial condition")
    spectrum = truncate(ft(raw), 1024)
    spectrum[0, 0] = 0
    meta = dict(frame=frame, field_shape=raw.shape, dtype=str(raw.dtype), axes="yx",
                raw_sha256=array_hash(raw), spectrum_sha256=array_hash(spectrum),
                raw_omega_rms=np.sqrt(np.mean(raw**2)), raw_max=np.max(abs(raw)),
                forced_re=spectrum[0, 4].real, transverse_re=spectrum[4, 0].real)
    return spectrum, meta


def measure(g, w, dt, t, step):
    desc, spec = diagnostics(g, w, dt)
    return dict(step=step, t=t, filtered=desc, shell=spec, field_id=array_hash(w))


def fail_reason(w, first, current=None):
    peak = np.max(abs(w))
    if not np.isfinite(peak) or peak > 1e4:
        return "spectral peak exceeded 1e4 or became non-finite"
    if current is not None:
        for key in ("energy", "enstrophy"):
            if current["filtered"][key] > 100*first["filtered"][key]:
                return f"{key} increased by more than 100x"
    return None


def reference(raw, identity, checkpoint, init_g):
    grid = Grid(1024, filtered=False)
    dt = HORIZON/REF_STEPS
    start = perf_counter()
    stepper = Native(grid, dt)
    state = grid.project(raw)
    fields = [init_g.project(state)]
    traces = [measure(init_g, fields[0], dt, 0., 0)]
    traces[0]["native"] = dict(energy=.5*grid.dot(state*grid.iq, state),
                                enstrophy=.5*grid.dot(state, state))
    completed = restarts = 0
    cpu = wall = extra = 0.
    if checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as saved:
            header = json.loads(saved["header"].item())
            if header["id"] != identity:
                raise ValueError("stale checkpoint")
            traces = header["traces"]
            fields = list(saved["fields"])
            completed = traces[-1]["step"]
            assert completed % 400 == 0 and completed < REF_STEPS
            cpu, wall, extra = header["cpu"], header["wall"], header["total_wall"]
            restarts = header["restarts"]+1
            # Only the previous RHS is needed to rebuild AB2 history. Discard
            # the dummy first update, then resume with the saved current state.
            stepper.advance(saved["previous"])
            state = saved["current"]
            assert array_hash(state) == header["state_id"]
    print(f"DNS starting at step {completed}  id={identity[:12]}", flush=True)
    failure = None
    for i in range(completed+1, REF_STEPS+1):
        t0, c0 = perf_counter(), process_time()
        result = stepper.advance(state)
        cpu += process_time()-c0
        wall += perf_counter()-t0
        after = result[0]
        failure = fail_reason(after, traces[0])
        if failure:
            break
        if i % 400 == 0:
            coarse = init_g.project(after)
            fields.append(coarse)
            row = measure(init_g, coarse, dt, i*dt, i)
            row["budget"] = budget(grid, state, result, dt)
            traces.append(row)
            failure = fail_reason(after, traces[0], row)
            if failure:
                break
            print(f"DNS {identity[:12]} {i}/{REF_STEPS} CPU {cpu:.1f}s", flush=True)
            if i != REF_STEPS:
                header = encode(dict(id=identity, traces=traces, cpu=cpu, wall=wall,
                                     total_wall=extra+perf_counter()-start, restarts=restarts,
                                     state_id=array_hash(after)))
                atomic(checkpoint, lambda f: np.savez(f, header=header, previous=state,
                                                     current=after, fields=np.stack(fields)))
        state = after
    values = np.stack(fields)
    return dict(id=identity, field_stack_id=array_hash(values), n=1024, dt=dt,
                attempted=i, status=failure or "complete", restarts=restarts,
                cpu_s=cpu, wall_s=wall, total_wall_s=extra+perf_counter()-start,
                trace=traces), values


def score(grid, w, target):
    def dot(v, u, metric):
        return grid.dot(v*metric, u)
    def relative(metric):
        return np.sqrt(dot(w-target, w-target, metric)/dot(target, target, metric))
    def spectrum(v):
        return np.array(shells(grid, v))[:, 1:65]
    pred, ref = spectrum(w), spectrum(target)
    e, z = np.linalg.norm(pred-ref, axis=1)/np.linalg.norm(ref, axis=1)
    dot_z = grid.dot(w, target)
    dot_e = dot(w, target, grid.iq)
    return dict(relative_spectrum_E=e, relative_spectrum_Z=z,
                velocity=relative(grid.iq), vorticity=relative(1.),
                dot_vorticity=dot_z, dot_velocity=dot_e,
                cc=dot_z/np.sqrt(grid.dot(w, w)*grid.dot(target, target)))


def average_error(grid, values, reference):
    weights = np.array([.5, 1, 1, 1, 1, .5])/5
    def mean(fields):
        s = np.array([shells(grid, v) for v in fields])[:, :, 1:65]
        return (s*weights[:, None, None]).sum(axis=0)
    p, r = mean(values), mean(reference)
    e, z = np.linalg.norm(p-r, axis=1)/np.linalg.norm(r, axis=1)
    return dict(mean_E=e, mean_Z=z)


def prediction(w0, name, steps):
    """Predict blindly. Only prefiltered initial coefficients reach this routine."""
    assert steps % 5 == 0
    grid = Grid(LES, backend="fftw")
    dt = HORIZON/steps
    stepper = Stepper(grid, name, dt, "E1")
    state = w0.copy()
    stepper.op(state)
    if name == "band":
        ring = stepper.op.ring
        ring.steps = ring.triggers = ring.caps = 0
        ring.max_excess = 0.
    values = [state]
    history = [measure(grid, state, dt, 0., 0)]
    cpu = wall = 0.
    failure = None
    start = perf_counter()
    for i in range(1, steps+1):
        t0, c0 = perf_counter(), process_time()
        result = stepper.advance(state)
        cpu += process_time()-c0
        wall += perf_counter()-t0
        after = result[0]
        failure = fail_reason(after, history[0])
        if failure:
            break
        if i % (steps//5) == 0:
            row = measure(grid, after, dt, i*dt, i)
            row["budget"] = budget(grid, state, result, dt)
            if name == "band":
                row["correction"] = ring.last.copy()
            history.append(row)
            values.append(after)
            failure = fail_reason(after, history[0], row)
            if failure:
                break
        state = after
    meta = dict(method=name, steps=steps, attempted=i, dt=dt,
                nominal_fft192=steps*cost(name), cpu_s=cpu, wall_s=wall,
                total_wall_s=perf_counter()-start, trace=history,
                status=failure or "complete")
    if name == "band":
        meta.update(checked=ring.steps, triggers=ring.triggers, capped=ring.caps,
                    excess=ring.max_excess)
    return meta, values


def experiment(path, frame, setup):
    raw, info = input_frame(path, frame)
    identity = hashlib.sha256(encode([setup, info]).encode()).hexdigest()
    sub = OUT/f"frame_{frame:02d}"
    sub.mkdir(exist_ok=True)
    done = sub/"complete.json"
    if done.exists():
        old = load(done)
        if (old["id"] != identity or
                not all(sha(sub/name) == sig for name, sig in old["files"].items())):
            raise ValueError(f"version mismatch in completed frame {frame}")
        print("verified complete, skipping", frame, flush=True)
        return
    g = Grid(LES)
    w0 = g.project(raw)
    publish(sub/"input.json", dict(info=info, id=identity, setup=setup, w0_id=array_hash(w0)))
    reference_file = sub/"dns.json"
    scratch = TMP/(identity+".npy")
    checkpoint = TMP/(identity+".npz")
    if reference_file.exists() and scratch.exists():
        dns = load(reference_file)
        fields = np.load(scratch, allow_pickle=False)
        if dns["id"] != identity or dns["field_stack_id"] != array_hash(fields):
            raise ValueError("reference cache mismatch")
        print("reusing audited reference", dns["field_stack_id"], flush=True)
    else:
        dns, fields = reference(raw, identity, checkpoint, g)
        atomic(scratch, lambda f: np.save(f, fields, allow_pickle=False))
        publish(reference_file, dns)
        checkpoint.unlink(missing_ok=True)
    assert np.array_equal(fields[0], w0)
    print(f"Frame {frame} DNS {dns['status']} {dns['cpu_s']:.1f}s", flush=True)
    if dns["status"] != "complete":
        print("FAILED REFERENCE", frame, flush=True)
    order = list(WORK)
    split = frame % len(order)
    order = order[split:]+order[:split]
    files = ["input.json", "dns.json"]
    for budget_tag in ("main", "work"):
        for name in order:
            if name == "ngm6" and budget_tag == "work":
                continue  # Same step count. Both comparisons use ngm6_main.
            steps = 500 if budget_tag == "main" else WORK[name]
            filename = f"{name}_{budget_tag}.json"
            file = sub/filename
            files.append(filename)
            if file.exists():
                old = load(file)
                if (old["id"] != identity or old["ref_id"] != dns["field_stack_id"]
                        or old["steps"] != steps or old["method"] != name):
                    raise ValueError("stale LES cache")
                continue
            meta, values = prediction(w0, name, steps)
            assert meta["trace"][0]["field_id"] == dns["trace"][0]["field_id"]
            meta.update(id=identity, ref_id=dns["field_stack_id"], budget=budget_tag)
            for j, (row, w, v) in enumerate(zip(meta["trace"], values, fields)):
                assert abs(row["t"]-j*.05) < 1e-14
                row["error"] = score(g, w, v)
            if meta["status"] == dns["status"] == "complete":
                meta.update(average_error(g, values, fields))
            else:
                print("INCOMPLETE", frame, filename, meta["status"], flush=True)
            publish(file, meta)
    publish(done, dict(id=identity, files={name: sha(sub/name) for name in files},
                       reference_id=dns["field_stack_id"], ngm6_work_reuses="ngm6_main",
                       peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print(f"Frame {frame} verified and archived", flush=True)


def configuration():
    return dict(protocol="faac7e4", zenodo=17173020, input="Case1-test.mat",
                file_sha256=EXPECTED, sources={f: sha(HERE/f) for f in SOURCES},
                dns_steps=REF_STEPS, horizon=HORIZON, work=WORK, main_steps=500,
                python=platform.python_version(), numpy=np.__version__,
                scipy=scipy.__version__, h5py=h5py.__version__)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dns-dir", required=True)
    parser.add_argument("--lane", type=int, choices=[0, 1], required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--nice", type=int, default=3)
    opts = parser.parse_args()
    os.sched_setaffinity(0, {opts.cpu})
    os.nice(opts.nice)
    source = Path(opts.dns_dir)/"Case1-test.mat"
    if sha(source) != EXPECTED:
        raise ValueError("dataset does not match the confirmed release")
    OUT.mkdir(exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    version = configuration()
    for idx in range(opts.lane, 20, 2):
        if version != configuration():
            raise RuntimeError("frozen solver or driver changed during this run")
        print(f"lane={opts.lane} cpu={opts.cpu} frame={idx}", flush=True)
        experiment(source, idx, version)
