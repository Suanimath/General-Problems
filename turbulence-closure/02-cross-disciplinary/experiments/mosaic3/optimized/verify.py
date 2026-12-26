"""Synthetic CPU check. Only one step is executed. Long JAX programs are traced."""

from __future__ import annotations

import argparse
from collections import Counter
from importlib.metadata import version
import json
from math import prod
import os
from pathlib import Path
import sys
from types import SimpleNamespace

if __name__ == "__main__" and os.environ.get("JAX_PLATFORMS") != "cpu":
    raise SystemExit("Run the synthetic audit with JAX_PLATFORMS=cpu")

import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from optimized import FourierMosaic
    from vendor_check._pinned import PIN
finally:
    sys.path.pop(0)


def traced_ffts(jaxpr):
    """Count scalar 2D transforms, expanding vmap batch dimensions and scan lengths."""
    result = Counter()
    for eq in jaxpr.eqns:
        op = eq.primitive.name
        if op == "fft":
            dims = eq.params["fft_lengths"]
            if len(dims) != 2 or dims[0] != dims[1]:
                raise ValueError(f"Unexpected FFT dimensions {dims}")
            batches = prod(eq.invars[0].aval.shape[:-2])
            op_name = ("FFT", "IFFT", "RFFT", "IRFFT")[int(eq.params["fft_type"])]
            result[op_name] += batches
        for sub in eq.params.values():
            if hasattr(sub, "eqns"):
                k = eq.params["length"] if op == "scan" else 1
                result.update({name: k * count for name, count in traced_ffts(sub).items()})
    return result


def trace_work(opt, n):
    """Trace the actual pinned apply (dynamic force) and the prepared JIT callable."""
    native = opt.native
    cfg = dict(native._cfg)
    dt = cfg.pop("dt") * cfg.pop("N") / n
    cfg.pop("grids")
    interval = round(native.k.HORIZON_TIMES[0] / dt)
    frames = len(native.k.HORIZON_TIMES)
    steps = frames * interval
    plan = opt.plan(n)
    dummy = np.zeros((n, n, 1, 2), dtype=np.float32)
    inputs = native._inputs("exponax", dummy, dt=dt, steps=steps,
                            snapshot_every=interval, **cfg)
    assert (plan.steps, plan.every, plan.dt) == (steps, interval, float(inputs["dt"][0]))
    apply, defaults = native._models["exponax"]

    def original(x, f):
        schema = SimpleNamespace(model_dump=lambda: {**defaults, **inputs, "v0": x, "forcing": f})
        return apply(schema)["snapshots"]

    spec = jax.ShapeDtypeStruct(dummy.shape, dummy.dtype)
    legacy, shape0 = jax.make_jaxpr(original, return_shape=True)(spec, spec)
    current, shape1 = jax.make_jaxpr(plan.run, return_shape=True)(spec)
    assert shape0 == shape1 == jax.ShapeDtypeStruct((frames, *dummy.shape), dummy.dtype)
    counts0, counts1 = traced_ffts(legacy), traced_ffts(current)
    target0 = dict(FFT=4 + frames, IFFT=2 + 2 * frames, RFFT=3 * steps + 1, IRFFT=9 * steps)
    target1 = dict(FFT=2 + frames, IFFT=1 + 2 * frames, RFFT=2 * steps + 1, IRFFT=8 * steps + frames)
    assert counts0 == target0, (counts0, target0)
    assert counts1 == target1, (counts1, target1)
    return dict(steps=steps, every=interval, dt=plan.dt, frames=frames,
                original=counts0, prepared=counts1)


def synthetic(n):
    x, y = np.meshgrid((np.arange(n) + 0.5) * 2 * np.pi / n,
                       (np.arange(n) + 0.5) * 2 * np.pi / n, indexing="ij")
    # Solenoidal, two unequal wavevectors and a velocity mean.
    a = np.cos(2*x + 3*y)
    b = np.sin(3*x - y)
    mixed = np.stack((0.21 + 0.3*a + 0.04*b, -0.14 - 0.2*a + 0.12*b), axis=-1)
    # High modes, including a Nyquist stripe. No mode editing before the solver.
    hi = mixed.copy()
    hi[..., 0] += 0.03*np.sin(n//2*y)
    hi[..., 1] -= 0.04*np.cos((n//2-1)*x)
    for name, v in (("rest", np.zeros_like(mixed)), ("mixed", mixed), ("high", hi)):
        yield name, v[:, :, None, :].astype(np.float32)


def errors(a, b):
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return dict(linf=float(np.max(np.abs(diff))),
                rel=float(np.linalg.norm(diff) / np.linalg.norm(np.asarray(b, dtype=float))))


def verify_step(opt, n):
    plan = opt.plan(n, 1, 1)
    assert plan is opt.plan(n, np.int64(1), every=1)
    metrics = {}
    for key, x in synthetic(n):
        original = opt.native.solve("exponax", x, steps=1, every=1)
        actual = opt.solve("exponax", x, steps=1, every=1)
        assert actual.dtype == np.float32 and actual.shape == (1, *x.shape)
        np.testing.assert_array_equal(actual, np.asarray(plan.run(jax.device_put(x))))
        delta = errors(actual, original)
        assert delta["rel"] < 5e-6 and delta["linf"] < 5e-6, delta
        metrics[key] = delta
        if key == "rest":
            # Exact continuum response from rest to the prescribed unit shear.
            damping = 0.1 + 0.002 * 4**2
            y = (np.arange(n) + 0.5) * (2 * np.pi / n)
            exact = np.zeros_like(x, dtype=np.float64)
            exact[:, :, 0, 0] = -np.expm1(-damping * (0.64/n)) / damping * np.sin(4*y)
            analytical = errors(actual[0], exact)
            assert analytical["rel"] < 1e-5 and analytical["linf"] < 1e-6, analytical
            metrics["rest_vs_continuum"] = analytical
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--grids", nargs="+", type=int, default=[32, 64, 128, 256])
    args = parser.parse_args()
    if jax.default_backend() != "cpu" or jax.config.x64_enabled:
        raise RuntimeError("Require single-precision CPU validation")
    opt = FourierMosaic(args.upstream)
    versions = {k: version(k) for k in ["jax", "jaxlib", "equinox", "exponax", "numpy"]}
    results = {}
    for n in args.grids:
        results[str(n)] = {"work": trace_work(opt, n), "single_step": verify_step(opt, n)}
    print(json.dumps(dict(mosaic=PIN, backend="cpu", versions=versions, grids=results),
                     indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
