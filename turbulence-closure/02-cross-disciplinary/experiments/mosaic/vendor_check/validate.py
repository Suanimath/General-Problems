"""CPU-only synthetic checks. No initial-state or trajectory files are opened."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import PIN, Mosaic
from ._pinned import Source


def vortex(n):
    """Divergence-free analytic mode on cell centers, asymmetric in x and y."""
    grid = 2 * np.pi * (np.arange(n) + 0.5) / n
    x, y = grid[:, None], grid[None, :]
    u = 0.3 * np.sin(2 * x) * np.cos(3 * y)
    v = -0.2 * np.cos(2 * x) * np.sin(3 * y)
    return np.stack([u, v], axis=-1)[:, :, None].astype(np.float32)


def shear(n, model, steps, dt):
    """Independent solution for nonzero mean + shear, with the MAC RK4 symbol."""
    h = 2 * np.pi / n
    mode = np.sin(4 * h * (np.arange(n) + 0.5))
    k2 = 16 if model == "exponax" else (2 * np.sin(2 * h) / h) ** 2
    rate = 0.1 + 0.002 * k2

    def gain(r):
        z = -r * dt
        if model == "exponax":
            return np.exp(z * steps)
        return (1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24) ** steps

    out = np.zeros((n, n, 1, 2))
    amplitude = 0.4 * gain(rate) + (1 - gain(rate)) / rate
    out[..., 0, 0] = 0.125 * gain(0.1) + amplitude * mode
    return out


def endpoints(api):
    n, every, dt = 32, 2, 0.02
    report = {}
    for model in ("exponax", "jax-cfd"):
        init = shear(n, model, 0, dt).astype(np.float32)
        exact = np.stack([shear(n, model, i * every, dt) for i in range(1, 5)])
        pred = api.solve(model, init, 4 * every, every)
        assert type(pred) is np.ndarray and pred.dtype == np.float32 and pred.shape == exact.shape
        err = float(np.max(np.abs(exact - pred)))
        assert err < 2e-5, (model, err)
        # Same static arguments exercise the warm path on a distinct nonlinear IC.
        forced = api.solve(model, vortex(n), 4 * every, every)
        assert np.isfinite(forced).all() and float(np.linalg.norm(forced[-1] - forced[0])) > 0.5
        _, laminar_error = api.laminar(model, n)
        assert laminar_error < (1e-4 if model == "exponax" else 0.04)
        report[model] = dict(
            shear_8_steps_linf=err, laminar_1000_steps_relative_l2=laminar_error,
            nonlinear_last_rms=float(np.sqrt(np.mean(forced[-1].astype(float)**2))),
        )
    return report


def field_scores(api):
    initial = vortex(128)
    errors = {}
    for n in (32, 64, 128, 256):
        resampled = api.initial(initial, n)
        errors[n] = float(np.max(np.abs(resampled - vortex(n))))
        assert errors[n] < 3e-7
    nyq = np.zeros_like(initial)
    nyq[::2, :, 0, 1], nyq[1::2, :, 0, 1] = 1.0, -1.0
    np.testing.assert_array_equal(api.resample(nyq, 128), nyq)
    assert np.max(np.abs(api.resample(nyq, 64))) == 0
    # Nonfinite failures persist, while a finite saturated error alone does not.
    targets = np.stack([vortex(64)] * 4)
    snapshots = np.stack([vortex(32) * a for a in (1.25, -2.0, 1.5, 1.0)])
    first = api.score(snapshots, targets)
    np.testing.assert_allclose(first["errors"], [0.25, 2.0, 0.5, 0], atol=1e-6)
    assert first["failure"] is None
    snapshots[1, 0, 0, 0, 1] = np.nan
    failed = api.score(snapshots, targets)
    np.testing.assert_allclose(failed["errors"], [0.25, 2, 2, 2], atol=1e-6)
    assert failed["failure"] == "solver output is not finite at t = 2"
    assert api.score(None, targets)["errors"] == [2.0] * 4
    return dict(cell_center_resample_linf=errors, capped=first, nonfinite=failed)


def timing_and_cost(api):
    def row(n, err, t, diverged=False):
        return dict(grid=n, median_errors=[err]*4, seconds_per_time=t, diverged=diverged)

    def run(seconds, failure=None):
        return dict(seconds=seconds, failure=failure)

    data = {
        "bracket": {"runs": [row(64, .05, 4), row(32, .2, 1)]},
        "upper": {"runs": [row(32, .1, .5)]},
        "miss": {"runs": [row(64, .21, 4), row(32, .2, 1)]},
        "diverged": {"runs": [row(32, .01, 1, True)]},
        "no_runs": {"runs": []},
    }
    got = api.cost(data)
    assert api.target == 0.1 and math.isclose(got["bracket"]["seconds"], 2)
    assert got["bracket"]["grids"] == (32, 64) and got["bracket"]["state"] == "reached"
    assert got["upper"] == dict(state="coarsest", seconds=.5, grids=(32,))
    assert got["miss"] == dict(state="not_reached", best=.2)
    assert got["diverged"] == dict(state="diverged") and "no_runs" not in got
    assert api.seconds_per_time([run(400), run(8), run(4)]) == 1.5
    assert api.seconds_per_time([run(400), run(8, "bad"), run(4)]) == 1
    assert api.seconds_per_time([run(400), run(8, "bad"), run(4, "bad")]) is None
    return got


class HarnessOnly(Mosaic):
    """Test the unmodified forward kernel with a cheap, known-error response."""

    def prepare(self, model):
        assert model == "exponax"

    def _apply(self, model, inputs):
        n = inputs["v0"].shape[0]
        expected_every = 100 * n // 64
        assert inputs["snapshot_every"] == expected_every
        assert inputs["steps"] == 4 * expected_every
        assert inputs["dt"][0] == np.float32(0.01 * 64 / n)
        assert inputs["viscosity"][0] == np.float32(0.002)
        assert inputs["linear_drag"][0] == np.float32(0.1)
        shape = (n, n, 1, 2)
        assert inputs["forcing"].shape == shape
        return {"snapshots": np.stack([inputs["v0"] * (1 + 8/n)] * 4)}


def harness(upstream):
    api = HarnessOnly(upstream)
    truth = {"horizon_times": np.arange(1, 5)}
    for s in (5, 6, 7):
        truth[f"initial_{s}"] = vortex(128) * s
        truth[f"truth_{s}"] = np.stack([vortex(64) * s] * 4)
    metrics = api.forward("exponax", truth)
    assert [r["grid"] for r in metrics["runs"]] == [32, 64, 128, 256]
    assert math.isclose(metrics["order"], 1, abs_tol=1e-5)
    assert math.isclose(metrics["error"], 8/256, abs_tol=1e-6)
    assert api.check(metrics) is None
    assert api.check({**metrics, "order": 0.79})[0] == "anomaly"
    metrics["runs"][0]["diverged"] = True
    assert api.check(metrics) is None
    metrics["runs"][1]["diverged"] = True
    assert api.check(metrics)[0] == "anomaly"
    return dict(known_order=1.0, returned_order=metrics["order"],
                known_error=8/256, returned_error=metrics["error"])


def main():
    if os.environ.get("JAX_PLATFORMS") != "cpu" or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Run with CUDA_VISIBLE_DEVICES='' and JAX_PLATFORMS=cpu")
    if not __debug__:
        raise RuntimeError("Disable Python optimization for validation")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    # Corrupt only the bytes returned to the loader, never the source tree.
    with patch.object(Path, "read_bytes", return_value=b"bad code"):
        try:
            Source(Path(args.upstream), "docs/scripts/scoreboard.py")
        except ValueError as exc:
            assert "Wrong Mosaic source" in str(exc)
        else:
            raise AssertionError("Missing source checksum guard")
    api = Mosaic(args.upstream)
    assert api.device.platform == "cpu"
    packages = ["jax", "jaxlib", "numpy", "scipy"]
    report = dict(pin=PIN, python=platform.python_version(), synthetic_cpu=True,
                  score=field_scores(api), mock_cost=timing_and_cost(api),
                  mock_forward=harness(args.upstream))
    if not args.score_only:
        report["native_solvers_n32"] = endpoints(api)
        packages += ["exponax", "equinox", "jax-cfd", "jaxtyping", "typing-extensions",
                     "wadler-lindig", "tree-math"]
    report["packages"] = {name: version(name) for name in packages}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
