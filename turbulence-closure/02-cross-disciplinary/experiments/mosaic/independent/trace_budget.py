"""Optional synthetic dry run. Trace only CPU JAX primitives and the custom host scheduler."""

import argparse
import ast
from collections import Counter
from contextlib import nullcontext
import json
from math import prod
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

os.environ.update(CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu", JAX_ENABLE_X64="false",
                  OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")

import numpy as np
from contract import BASES, Bundle, GRIDS, HERE, METHODS, identity, nominal, require, verify_sources


def synthetic(n):
    x = np.arange(n*n*2, dtype=np.float32).reshape(n, n, 1, 2)/(2.*n*n)
    x.flags.writeable = False
    return x


def fft_operations(program, layers=()):
    """Expand static scan multiplicities and count each batched field individually."""
    for eq in getattr(program, "jaxpr", program).eqns:
        name = eq.primitive.name
        params = eq.params
        if name == "fft":
            lengths = params["fft_lengths"]
            lanes = prod(eq.invars[0].aval.shape[:-len(lengths)])
            yield layers, lengths, params["fft_type"].name, lanes
        for child in params.values():
            if hasattr(getattr(child, "jaxpr", child), "eqns"):
                new = (*layers, params["length"]) if name == "scan" else layers
                yield from fft_operations(child, new)


def solver_trace(api, m, n, jax):
    """Trace exactly the upstream adapter's reconstructed apply arguments on synthetic input."""
    sample, args = synthetic(n), {}
    every, steps = 25*n//16, 25*n//4

    def intercept(label, inputs):
        require(m == label, "solver route")
        args.update(inputs)
        return {"snapshots": None}

    with patch.object(api, "_apply", side_effect=intercept):
        api.solve(m, sample)
    apply, defaults = api._models[m]
    require(np.array_equal(args["v0"], sample) and args["steps"] == steps
            and args["snapshot_every"] == every, ("snapshot spacing", m, n))
    require(args["domain_extent"] == 2*np.pi, ("domain", m, n))
    for key, value in (("dt", .64/n), ("viscosity", .002), ("linear_drag", .1)):
        require(float(args[key][0]) == float(np.float32(value)), (m, n, key))
    force = args["forcing"]
    y = (np.arange(n)+.5)/n*2*np.pi
    require(np.max(abs(force[:, :, 0, 0]-np.sin(4*y))) < 1.e-7 and np.all(force[..., 1] == 0),
            ("force", m, n))

    def solve(v, f):
        return apply(SimpleNamespace(model_dump=lambda: {**defaults, **args, "v0": v, "forcing": f}))

    program, result = jax.make_jaxpr(solve, return_shape=True)(sample, force)
    require(result["snapshots"].shape == (4, n, n, 1, 2)
            and result["snapshots"].dtype == np.float32, ("snapshots", m, n))
    step, outside = Counter(), Counter()
    for scan, lengths, kind, batch in fft_operations(program):
        require(tuple(lengths) == (n, n), ("FFT shape", m, n))
        if scan:
            require(prod(scan) == steps, ("scan length", m, n, scan))
            step[kind] += batch
        else:
            outside[kind] += batch
    if m == "exponax":
        require(step == {"IRFFT": 9, "RFFT": 3}, ("ETDRK2", step))
        require(outside == {"IFFT": 10, "FFT": 8, "RFFT": 1}, ("setup/snapshots", outside))
        require(nominal(m, n)[2] == sum(step.values())*steps, ("core estimate", m, n))
    else:
        require(step == {"IRFFT": 4, "RFFT": 4} and not outside, ("pressure projection", step))
    return dict(steps=steps, every=every, per_step=step, outside_steps=outside,
                force_sha256=identity(force))


class Stream(nullcontext):
    """Count FFTs at mock launch, never multiply the one-time capture cost into the solve."""

    def __init__(self):
        super().__init__()
        self.trace = Counter()
        self.pending = None
        self.frames = []

    def begin_capture(self):
        self.pending = Counter()

    def add(self, key):
        (self.trace if self.pending is None else self.pending)[key] += 1

    def end_capture(self):
        record, self.pending = self.pending, None
        return SimpleNamespace(launch=lambda stream: stream.trace.update(record))

    def synchronize(self):
        pass


class Buffer:
    def __init__(self, shape, dtype):
        self.shape, self.dtype = shape, dtype

    def fill(self, _):
        pass

    def get(self):
        return np.zeros(self.shape, self.dtype)

    def set(self, array):
        self.upload = array

    def __getitem__(self, i):
        return i


def schedule_class():
    """Reuse only host control flow. No import of engine, CuPy, CUDA or nvRTC."""
    import method
    stream = Stream()

    def transform(n, count, forward, stream):
        return lambda *unused: stream.add(("fft", n, count, forward))

    def kernel(label):
        def dispatch(grid, block, args, stream):
            if label == "march":
                stream.add(("stage", int(args[1])))
        return dispatch

    def frame(i, buf):
        require(i == len(stream.frames), "frame index")
        stream.frames.append(sum(v for k, v in stream.trace.items() if k[0] == "stage"))

    cp = SimpleNamespace(
        empty=Buffer, zeros=Buffer, asarray=np.asarray, copyto=frame,
        cuda=SimpleNamespace(Stream=lambda **kw: stream, get_elapsed_time=lambda *a: 0.,
            Event=lambda: SimpleNamespace(record=lambda s: None, synchronize=lambda: None)))
    scope = dict(cp=cp, np=np, VISC=.002, step_size=method.step_size, perf_counter=perf_counter,
                 F=np.float32, I=np.int32, Z=np.complex64, Transform=transform, geometry=method.geometry,
                 kernels=lambda: {k: kernel(k) for k in ("initial", "lift", "advection", "march", "velocity")})
    src = HERE.parent/"engine.py"
    functions = [f for f in ast.parse(src.read_bytes()).body
                 if getattr(f, "name", "") in ("constant_arrays", "Engine")]
    exec(compile(ast.Module(functions, []), str(src), "exec"), scope)
    return scope["Engine"], stream, method.Method


def custom_trace(m, n):
    Engine, stream, Method = schedule_class()
    factor, scheme, cap, loss, comp = METHODS[m]
    solver = Method(m, factor=factor, stepper=scheme, cap=cap, loss=loss, compensation=comp)
    engine = Engine(n, solver)
    # Dry zero-argument initialization and graph capture belong to the first plan.
    stream.trace.clear()
    fields = synthetic(n)
    engine.solve(fields)
    require(np.array_equal(engine.input.upload, fields[:, :, 0].transpose(2, 0, 1)),
            ("upload order", m, n))
    require(engine.fx+1j*engine.fy == np.complex64(-2*np.exp(4j*np.pi/n)), ("mode", m, n))
    rhs, pad, core, with_io = nominal(m, n)
    expected = {("fft", n, 2, True): 1, ("fft", n, 8, False): 1,
                ("fft", pad, 4, False): rhs, ("fft", pad, 1, True): rhs}
    observed = {k: v for k, v in stream.trace.items() if k[0] == "fft"}
    require(observed == expected, ("FFT launches", m, n, observed))
    per_step = {"if4": 1, "rk4": 4, "etd2": 2}[scheme]
    require(stream.frames == [(i+1)*(25*n//16)*per_step+9*(scheme == "if4") for i in range(4)],
            ("trajectory", m, n))
    return dict(quad=pad, cumulative_rhs=stream.frames, core_equiv=core,
                compact_io_div_ten=with_io/(10*25*n//4) if m == "compact" else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    root = Bundle.production(p.parse_args().work)
    verify_sources(root)  # code hashes only
    sys.path.insert(0, str(HERE.parent))
    import jax
    from vendor_check import Mosaic
    require(all(d.platform == "cpu" for d in jax.devices()), "CPU only")
    api = Mosaic(root.source)
    traces = {}
    for n in GRIDS:
        upstream = {m: solver_trace(api, m, n, jax) for m in BASES}
        require(len({v["force_sha256"] for v in upstream.values()}) == 1, ("force identity", n))
        custom = {m: custom_trace(m, n) for m in METHODS}
        traces[n] = dict(upstream=upstream, custom=custom)
    print(json.dumps(dict(synthetic=True, jax=jax.__version__, traces=traces), indent=2))


if __name__ == "__main__":
    main()
