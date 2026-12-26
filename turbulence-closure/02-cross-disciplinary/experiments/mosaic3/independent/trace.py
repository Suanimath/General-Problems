"""Trace only synthetic CPU inputs. The submitted GPU runtime is never imported."""
from collections import Counter
import json
from math import prod
import os
from pathlib import Path
import sys
from unittest.mock import patch

os.environ.update(CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu", JAX_ENABLE_X64="false")
import numpy as np
from bridge import HERE, SECOND, previous, reuse, offline
from contract import BASES, FIRST, GRIDS, SOLVERS, Bundle, identity, prior, require, second
from registry import SHAPES, fourier_full, nominal
from support import certificate, arrays

old = previous("trace")
tracer = prior("trace_budget")


def fourier(api, method, n, base, jax):
    """Check both static scans, all batch dimensions, force and plans before XLA lowering."""
    s, f = 25*n//4, 4
    samples = []
    provider = api._inputs

    def recorded(*a, **kw):
        packet = provider(*a, **kw)
        samples.append(packet)
        return packet

    engine, _ = scheduler(api=api)
    with patch.object(api, "_inputs", side_effect=recorded):
        plan = engine(n, method).plan
    [given] = samples
    require(identity(given["forcing"]) == base["force_sha256"] and not np.any(given["v0"]),
            ("unexpected prepared data", n))
    require((plan.steps, plan.frames, plan.every, plan.dt) ==
            (s, f, s//f, float(np.float32(.64/n))), ("fourier clock", n))
    shape = jax.ShapeDtypeStruct((n, n, 1, 2), np.float32)
    tree, result = jax.make_jaxpr(plan.run, return_shape=True)(shape)
    require(result.shape == (f, *shape.shape) and result.dtype == shape.dtype, "fourier output")
    inside, outside = Counter(), Counter()
    for scan, lengths, kind, count in tracer.fft_operations(tree):
        require(tuple(lengths) == (n, n), "wrong transform shape")
        if scan:
            require(scan == (f, s//f), ("wrong propagation or snapshot interval", scan))
        (inside if scan else outside)[kind] += count
    require(inside == dict(IRFFT=8, RFFT=2) and outside == dict(
            RFFT=1, IRFFT=f, FFT=2+f, IFFT=1+2*f), ("Fourier plan", inside, outside))
    def weight(table):
        return sum(lanes*(2 if kind in ("FFT", "IFFT") else 1) for kind, lanes in table.items())
    require(weight(inside)*s+weight(outside) == fourier_full(n), "weighted real-transform count")
    return dict(steps=s, every=s//f, per_step=inside, outside_steps=outside, core=10*s,
                weighted_with_io=fourier_full(n), force_sha256=identity(given["forcing"]))


def traces(bundle, spec):
    import jax
    from vendor_check import Mosaic
    require(jax.__version__ == "0.10.0" and all(x.platform == "cpu" for x in jax.devices()),
            "use the CPU JAX 0.10.0 solver environment")
    api = Mosaic(bundle.source)
    traces = {}
    models = spec.methods()
    check = reuse(old.one_case, engines=scheduler, operator_table=attributes, expected_events=events)
    for n in GRIDS:
        raw = {m: tracer.solver_trace(api, m, n, jax) for m in BASES}
        prepared = fourier(api, models["fourier"], n, raw["exponax"], jax)
        others = {m: check(m, n, p, None) for m, p in models.items() if m != "fourier"}
        for m in SHAPES:
            others[m].update(certificate(m, n, models[m]))
        traces[n] = dict(upstream=raw, fourier=prepared, custom=others)
        for m in SOLVERS:
            for a, b in zip(nominal(m, n), spec.transforms(n, m), strict=True):
                require(a == b or abs(a-b) < 1.e-8, ("main FFT accounting", m, n))
    return dict(synthetic=True, jax=jax.__version__, traces=traces)


def scheduler(_unused=None, api=None):
    """Use actual routing, scheduler and graph actions with inert arrays except Exponax on CPU."""
    import pair
    import stress
    previous_engine, stream = reuse(old.engines, HERE=SECOND)(pair)
    parent = previous_engine.__globals__
    update = parent["operators"]()["update"]

    def momentum(grid, block, args, stream):
        require(args[-1].shape == (2, args[0]), "momentum plan")
        stream.active.append(("shift_lift", int(args[1])))

    def deviator(grid, block, args, stream):
        require(args[-1].shape == (2, args[0]), "tensor plan")
        stream.active.append(("advection",))

    def next_state(grid, block, args, stream):
        require(args[13].shape == args[14].shape == (2, args[-1]), "tensor stride")
        update(grid, block, args, stream)

    env = dict(parent, HERE=HERE.parent, PREV=SECOND.parent, previous=previous_engine,
               geometry=stress.geometry, Shape=stress.Shape, Spectral=stress.Spectral,
               operators=lambda:dict(momentum=momentum, deviator=deviator, update=next_state))
    old.select(HERE.parent/"engine.py", {"build", "Momentum", "Peer", "Engine", "source"}, env)
    env["Peer"].native = api
    require(env["source"]().count("project(raw") == 2, "projection of both shifts")
    return env["Engine"], stream


def events(m, n):
    for event in old.expected_events(m, n):
        if m in SHAPES and event[0] == "fft" and event[2] in (1, 4):
            event = ("fft", event[1], 2, event[3])
        yield event


def attributes(m, n, engine):
    return (arrays if m in SHAPES else old.operator_table)(m, n, engine)


def pin(manifest, revision, proof):
    """Only registered, committed scripts and their synthetic certificates enter this digest."""
    import re
    import subprocess
    from hashlib import sha256
    from contract import SUBMISSION, digest, read

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=HERE)

    require(re.fullmatch("[0-9a-f]{7,40}", revision), "expected a hexadecimal submission commit")
    sha = git("rev-parse", "--verify", revision+"^{commit}").decode().strip()
    require(sha == SUBMISSION, "wrong third-round registration")
    top = Path(git("rev-parse", "--show-toplevel").decode().strip())
    for rel, expected in manifest.items():
        path = (HERE.parent/rel).resolve()
        require(any(path.is_relative_to(p.parent) for p in (HERE, SECOND, FIRST))
                and "results" not in path.parts and path.suffix in (".py", ".cu", ".json", ".md"),
                ("unexpected source", rel))
        require(digest(path) == expected and git("show", sha+":"+str(path.relative_to(top))) ==
                path.read_bytes(), ("different committed source", rel))
    path = HERE/"pins.json"
    file = HERE/"synthetic_budget.json"
    obj = dict(submission=sha, local=manifest, prior_inputs_blob=second.FIXED["prior_inputs_blob"],
               synthetic_sha256=sha256(proof.encode()).hexdigest())
    if path.exists():
        require(read(path) == obj and digest(file) == obj["synthetic_sha256"],
                "inconsistent existing registration")
        return
    file.write_text(proof)
    with path.open("x") as stream:
        stream.write(json.dumps(obj, indent=2, sort_keys=True)+"\n")


def main():
    import argparse
    from contract import FIXED, configuration, read, verify_sources
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--freeze", metavar="COMMIT", help="pin one complete registered submission")
    args = p.parse_args()
    offline(args.work)
    bundle = Bundle.production(args.work)
    second.verify_sources(bundle)
    sys.path.insert(0, str(HERE.parent))
    import spec
    require(configuration() == spec.config(), "registered parameters or order")
    if not args.freeze:
        verify_sources(bundle)
        require(spec.manifest() == FIXED["local"], "source list")
    observed = traces(bundle, spec)
    text = json.dumps(observed, indent=2, allow_nan=False)+"\n"
    if args.freeze:
        pin(spec.manifest(), args.freeze, text)
    else:
        require(json.loads(text) == read(HERE/"synthetic_budget.json"), "changed traces or certificates")
    print(text, end="")


if __name__ == "__main__":
    main()
