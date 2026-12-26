"""Trace upstream JAXPRs and replay the two submitted host schedulers on fake CPU streams."""

import argparse
import ast
from collections import Counter
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

os.environ.update(CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu", JAX_ENABLE_X64="false",
                  OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np
from contract import (BASES, Bundle, FIRST, GRIDS, HERE, METHODS, OLD, SOLVERS, TWIN,
                      configuration, nominal, prior, require, stages, verify_sources)


tracer = prior("trace_budget")


class Stream(nullcontext):
    def __init__(self):
        super().__init__()
        self.events = []
        self.active = self.events

    def begin_capture(self):
        self.active = []

    def end_capture(self):
        recorded = tuple(self.active)
        self.active = self.events
        return SimpleNamespace(launch=lambda s: s.events.extend(recorded))

    def synchronize(self):
        pass


def select(path, keys, env):
    selected = [item for item in ast.parse(path.read_bytes()).body if getattr(item, "name", "") in keys]
    require(len(selected) == len(keys), ("missing scheduler", path))
    exec(compile(ast.Module(selected, []), str(path), "exec"), env)


def engines(pair):
    """Use the exact two host classes, supplying inert CPU stand-ins for all GPU calls."""
    import method
    stream = Stream()

    def plan(n, count, forward, stream):
        return lambda x, y: stream.active.append(("fft", n, count, forward))

    def dispatch(label):
        def send(grid, block, args, stream):
            length = {"update": 4, "twin": 4, "march": 1, "shift_lift": 1}.get(label, 0)
            stream.active.append((label, *(int(x) for x in args[1:1+length])))
        return send

    buf = tracer.Buffer
    cp = SimpleNamespace(
        empty=buf, zeros=buf, empty_like=lambda x: buf(x.shape, x.dtype), asarray=np.asarray,
        copyto=lambda i, _: stream.active.append(("frame", i)),
        cuda=SimpleNamespace(Stream=lambda **kw: stream, get_elapsed_time=lambda *a: 0.,
            Event=lambda: SimpleNamespace(record=lambda s: None, synchronize=lambda: None)))
    env = dict(cp=cp, np=np, F=np.float32, I=np.int32, Z=np.complex64, VISC=.002, Transform=plan,
               perf_counter=perf_counter, step_size=method.step_size, geometry=method.geometry,
               kernels=lambda: {k: dispatch(k) for k in ("initial", "lift", "advection", "march", "velocity")})
    select(FIRST.parent/"engine.py", {"constant_arrays", "Engine"}, env)
    env.update(First=env["Engine"], Pair=pair.Pair, factors=pair.factors, DUAL=pair.DUAL, TAPS=pair.TAPS,
               FORMULAS=pair.FORMULAS, operators=lambda: {k: dispatch(k) for k in ("shift_lift", "update", "twin")})
    select(HERE.parent/"engine.py", {"build", "Alternating", "Engine"}, env)
    return env["Engine"], stream


def expected_events(m, n):
    p = METHODS[m]
    _, size, _, _ = nominal(m, n)
    every = 25*n//16
    yield ("fft", n, 2, True)
    yield ("initial",)

    def bracket(sign):
        yield ("lift",) if sign == 0 else ("shift_lift", sign)
        yield ("fft", size, 4, False)
        yield ("advection",)
        yield ("fft", size, 1, True)

    for step in range(4*every):
        if m in OLD:
            if p["stepper"] == "etd2":
                modes = (4, 5)
            elif p["stepper"] == "rk4" or step < 3:
                modes = range(4)
            else:
                modes = (-1,)
            for mode in modes:
                yield from bracket(0)
                yield ("march", mode)
        else:
            twin = p["scheme"] in TWIN
            rule = p["rule"]
            for half in range(p["halves"]):
                k = step*p["halves"]+half
                if k < 4:
                    modes = range(4)
                else:
                    modes = (4, 5) if twin else (-1,)
                for mode in modes:
                    negative = rule == "interlace" and (mode == 5 if twin else k % 2)
                    sign = -1 if negative else 1
                    both = rule == "exact" or (k < 4 and rule != "grid")
                    yield from bracket(sign)
                    if both:
                        yield from bracket(-sign)
                    yield ("twin" if twin else "update", mode, sign, int(both), int(rule == "exact"))
        if (step+1) % every == 0:
            yield ("frame", step//every)
    yield ("velocity",)
    yield ("fft", n, 8, False)


def operator_table(m, n, engine):
    cfg = METHODS[m]
    size = nominal(m, n)[1]
    dt = .64/n
    h = dt/cfg.get("halves", 1)
    i, j = np.indices((n, n//2+1))
    i = np.where(i < n//2, i, i-n)
    q, a = i*i+j*j, np.maximum(abs(i), j)
    if m in OLD or cfg["rule"] == "grid":
        use = (a < n//2) & (3*a < size)
    else:
        # Integer comparison at rational widths, independent of the submitted float expression.
        tenths = int(round(10*cfg["width"]))
        use = (a < n//2) & (900*q < 2*(tenths*size)**2)
    index = np.where(use & (q != 0), (i % size)*(size//2+1)+j, -1)
    require(engine.dt == dt and engine.m == size and np.array_equal(index, engine.index),
            ("time step or active frequencies", m, n))
    factor = 1.
    if m not in OLD:
        require(engine.h == h, ("internal step", m, n))
        angle = 0. if cfg["rule"] == "grid" else np.pi/(2*size)
        phase = np.exp(1j*angle*(i+j))
        require(np.max(abs(phase-engine.phase)) < 8.e-8, ("phase table", n, m))
        if cfg["cap"] and cfg["mapping"] == "clock":
            factor = (1+(4*h/cfg["cap"])**16)**(-1/16)
        if cfg["scheme"] == "cancel":
            expected = np.r_[np.array([4622, -921, -1087, 4293, -163])/2048.,
                             np.array([-212, 21, -191, -205])/256.]
            require(np.array_equal(engine.tap, expected), ("transposed five-step weights", m, n))
    force = -2*np.exp(4j*np.pi/n)*factor
    require(abs(complex(engine.fx, engine.fy)-force) < 1.3e-7, ("force projection", n, m))
    return dict(internal_h=h, active_half_nonzero=int(np.count_nonzero(index >= 0)))


def one_case(m, n, method, pair):
    factory, stream = engines(pair)
    engine = factory(n, method)
    detail = operator_table(m, n, engine)
    stream.events.clear()  # exclude graph creation and dry-run calls
    sample = tracer.synthetic(n)
    engine.solve(sample)
    require(np.array_equal(engine.input.upload, sample[:, :, 0].transpose(2, 0, 1)),
            ("wrong input order", m, n))
    calls = Counter()
    boundaries = []
    for pos, (got, expected) in enumerate(zip(stream.events, expected_events(m, n), strict=True)):
        require(got == expected, ("dispatch discrepancy", m, n, pos, got, expected))
        calls[got[0]] += 1
        if got[0] == "frame":
            boundaries.append(calls["advection"])
        if got[0] == "shift_lift" and got[1] < 0:
            calls["negative"] += 1
    count, size, core, total = nominal(m, n)
    require(boundaries == [stages(m, j*(25*n//16)) for j in range(1, 5)]
            and calls["advection"] == count, ("RHS count", m, n))
    return dict(**detail, quadrature=size, cumulative_rhs=boundaries, negative=calls["negative"],
                core=core, with_io=total, calls=len(stream.events))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    root = Bundle.production(p.parse_args().work)
    pins = verify_sources(root)
    sys.path.insert(0, str(HERE.parent))
    import pair
    import spec
    import jax
    from vendor_check import Mosaic
    require(all(x.platform == "cpu" for x in jax.devices()), "CPU only")
    require(spec.config() == configuration() and spec.manifest() == pins["local"], "registered config")
    api = Mosaic(root.source)
    results = {}
    for n in GRIDS:
        upstream = {m: tracer.solver_trace(api, m, n, jax) for m in BASES}
        custom = {m: one_case(m, n, p, pair) for m, p in spec.methods().items()}
        for m in SOLVERS:
            for a, b in zip(nominal(m, n), spec.transforms(n, m), strict=True):
                require(a == b or abs(a-b) < 1.e-8, ("registered cost discrepancy", m, n))
        results[n] = dict(upstream=upstream, custom=custom)
    print(json.dumps(dict(synthetic=True, jax=jax.__version__, traces=results), indent=2))


if __name__ == "__main__":
    main()
