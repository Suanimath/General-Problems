"""Case 1 CUDA rollouts in a fresh directory. Run with -B to avoid bytecode."""
import os
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from cuda_solver import CudaStepper, ROLLOUT
from budget_run import cost
from holdout import (EXPECTED, HORIZON, REF_STEPS, WORK, array_hash, average_error,
                     fail_reason, input_frame, measure, publish, score, sha)
from run import budget, shells
from solver import Grid, LES


def integrate(w0, method, steps, dt, gap, graph=True):
    """w0 is already projected. Keep high-resolution DNS out of all LES calls."""
    if steps <= 0 or gap <= 0 or steps % gap:
        raise ValueError("expected an integer number of output intervals")
    begin = perf_counter()
    dns = method == "dns"
    grid = Grid(1024, filtered=False) if dns else Grid(LES)
    target = Grid(LES) if dns else grid
    coarse = target.project(w0) if dns else w0
    values = [coarse]
    trace = [measure(target, coarse, dt, 0., 0)]
    if dns:
        trace[0]["native"] = dict(energy=.5*grid.dot(w0*grid.iq, w0),
                                   enstrophy=.5*grid.dot(w0, w0))
    st = CudaStepper(grid, method, dt, w0, graph)
    stream = torch.cuda.current_stream()
    stream.synchronize()
    setup = perf_counter() - begin
    gpu_s = wall = 0.
    failure = None
    peak = float(st.peak)
    for end in range(gap, steps+1, gap):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = perf_counter()
        start.record()
        for i in range(end-gap+1, end+1):
            if i == end:
                old = st.w.clone()
            st.advance(first=i == 1)
        stop.record()
        stop.synchronize()
        wall += perf_counter() - t0
        gpu_s += start.elapsed_time(stop) / 1000
        failed_at = int(st.failed)
        if failed_at:
            failure = "spectral peak exceeded 1e4 or became non-finite"
            break
        peak = float(st.peak)
        result = tuple(x.cpu().numpy() if x is not None else None for x in st.result)
        coarse = target.project(result[0]) if dns else result[0]
        # CUDA graph outputs are reused. cpu() above gives an independent copy.
        values.append(coarse)
        row = measure(target, coarse, dt, end*dt, end)
        row["budget"] = budget(grid, old.cpu().numpy(), result, dt)
        if st.band:
            row["correction"] = st.band.diagnostics()
        trace.append(row)
        failure = fail_reason(result[0], trace[0], row)
        if failure:
            break
        if dns or end % 10000 == 0:
            print(f"{method} {end}/{steps} CUDA events {gpu_s:.3f}s", flush=True)
    meta = dict(method=method, backend="cuda-graph" if graph else "cuda",
                n=grid.n, dt=dt, gap=gap, steps=steps, attempted=failed_at or end,
                executed=int(st.count), status=failure or "complete", trace=trace,
                max_sampled_peak=peak, gpu_s=gpu_s, wall_s=wall, setup_s=setup,
                total_wall_s=perf_counter()-begin)
    if st.band and not failed_at:
        triggers, caps, excess = st.band.stats.tolist()
        meta.update(checked=end, triggers=int(triggers), capped=int(caps), excess=excess)
    if not dns:
        meta["nominal_fft192"] = steps*cost(method)
    print(f"{method} {meta['status']} {meta['attempted']}/{steps}, GPU {gpu_s:.4f}s", flush=True)
    return meta, np.stack(values)


def short(raw, frame, out, graph, check=None):
    grid = Grid(LES)
    initial = grid.project(raw)
    dns, fields = integrate(raw, "dns", REF_STEPS, HORIZON/REF_STEPS, REF_STEPS//5, graph)
    dns["field_stack_id"] = array_hash(fields)
    publish(out/"dns.json", dns)
    if dns["status"] != "complete":
        raise RuntimeError("DNS failure, no valid reference")
    if check:
        check("dns", dns, fields)
    order = list(WORK)
    split = frame % len(order)
    order = order[split:] + order[:split]
    for tag in ("main", "work"):
        for name in order:
            if tag == "work" and name == "ngm6":
                continue  # same 500-step trajectory as ngm6_main
            steps = 500 if tag == "main" else WORK[name]
            label = f"{name}_{tag}"
            meta, values = integrate(initial, name, steps, HORIZON/steps, steps//5, graph)
            meta.update(ref_id=dns["field_stack_id"], budget=tag)
            for row, v, ref in zip(meta["trace"], values, fields):
                row["error"] = score(grid, v, ref)
            if meta["status"] == "complete":
                meta.update(average_error(grid, values, fields))
            publish(out/f"{label}.json", meta)
            if check:
                check(label, meta, values)


def long(initial, frame, out, methods, steps, graph):
    grid = Grid(LES)
    split = (0, 9, 19).index(frame) % len(methods)
    for method in methods[split:] + methods[:split]:
        meta, values = integrate(initial, method, steps, .0005, 500, graph)
        for row in meta["trace"]:
            row.pop("shell")
            row.setdefault("budget", None)
        filename = out/f"{frame:02d}-{method}.npz"
        np.savez_compressed(filename, spectra=np.asarray([shells(grid, w) for w in values]))
        meta.update(frame=frame, spectra_sha256=sha(filename))
        publish(filename.with_suffix(".json"), meta)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dns-dir", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path, help="new directory outside CPU archives")
    p.add_argument("--frames", nargs="+", type=int, choices=range(20), default=[0])
    p.add_argument("--mode", choices=("short", "long"), default="short")
    p.add_argument("--long-steps", type=int, default=100000)
    p.add_argument("--methods", nargs="+", choices=tuple(WORK), default=list(WORK))
    p.add_argument("--eager", action="store_true", help="disable CUDA graphs, stay on GPU")
    p.add_argument("--check-cpu", action="store_true", help="verify short run against CPU archive")
    args = p.parse_args()
    if len(set(args.frames)) != len(args.frames) or len(set(args.methods)) != len(args.methods):
        p.error("duplicate frames or methods")
    if args.mode == "long":
        if args.check_cpu or not set(args.frames) <= {0, 9, 19}:
            p.error("long runs support frames 0,9,19 and no short-window verification")
        if args.long_steps <= 0 or args.long_steps % 500:
            p.error("--long-steps must be a positive multiple of 500")
    elif args.methods != list(WORK) or args.long_steps != 100000:
        p.error("the short protocol runs all four methods and both budgets")
    if not torch.cuda.is_available():
        p.error("CUDA unavailable, check CUDA_VISIBLE_DEVICES and PyTorch")
    path = args.dns_dir/"Case1-test.mat"
    if sha(path) != EXPECTED:
        p.error("unexpected Case 1 test data digest")
    root = args.out.resolve()
    if root.is_relative_to(ROLLOUT) or root.is_relative_to(ROLLOUT.parent/"long_run"):
        p.error("choose a separate GPU output directory")
    root.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), Path(__file__).with_name("cuda_solver.py"),
               *(ROLLOUT/name for name in ("solver.py", "ring.py", "holdout.py",
                                           "run.py", "budget_run.py"))]
    if args.check_cpu:
        from verify import Archive
        sources.append(Path(__file__).with_name("verify.py"))
    publish(root/"run.json", dict(mode=args.mode, frames=args.frames,
                                  cuda=torch.version.cuda, torch=torch.__version__,
                                  device=torch.cuda.get_device_name(), precision="float64/complex128",
                                  input_sha256=EXPECTED, source_sha256={s.name: sha(s) for s in sources},
                                  graph=not args.eager, check_cpu=args.check_cpu))
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        for frame in args.frames:
            raw, info = input_frame(path, frame)
            initial = Grid(LES).project(raw)
            out = root/f"frame_{frame:02d}"
            out.mkdir()
            publish(out/"input.json", dict(info=info, w0_id=array_hash(initial)))
            print(f"frame {frame:02d} on {torch.cuda.get_device_name()}", flush=True)
            if args.mode == "short":
                check = Archive(frame, info, initial) if args.check_cpu else None
                short(raw, frame, out, not args.eager, check)
                if check:
                    publish(out/"verification.json", check.finish())
            else:
                long(initial, frame, out, args.methods, args.long_steps, not args.eager)
            publish(out/"complete.json", dict(files={f.name: sha(f) for f in sorted(out.iterdir())}))


if __name__ == "__main__":
    main()
