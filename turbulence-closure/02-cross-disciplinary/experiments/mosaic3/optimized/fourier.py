"""Pinned Exponax step_fourier with shape-specific setup cached across calls."""

from __future__ import annotations

from dataclasses import dataclass
from os import PathLike
from pathlib import Path
import sys
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

# The original adapter owns the source hash checks, physics and package pins.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "mosaic"))
try:
    from vendor_check.adapter import Mosaic, SOLVERS, _field
finally:
    sys.path.pop(0)


def _positive(i):
    return isinstance(i, (int, np.integer)) and not isinstance(i, bool) and i > 0


@dataclass(frozen=True)
class Plan:
    """run(v0) accepts a JAX-traceable field. solve(v0) has the host ABI."""

    n: int
    steps: int
    every: int
    dt: float
    device: jax.Device
    run: Callable

    @property
    def frames(self):
        return self.steps // self.every

    def solve(self, v0):
        _field(v0, n=self.n)
        with jax.default_device(self.device):
            out = self.run(v0)
            jax.block_until_ready(out)
            return _field(np.asarray(jax.device_get(out)), n=self.n, frames=self.frames)


class FourierMosaic:
    """Accept a verified vendor_check.adapter.Mosaic or the upstream source path."""

    def __init__(self, upstream):
        self.native = (Mosaic(upstream) if isinstance(upstream, (str, PathLike))
                       else upstream)
        self.native.prepare("exponax")
        self._api = self.native.sources[f"{SOLVERS}/exponax/tesseract_api.py"].definitions(
            "_velocity_to_vorticity _vorticity_to_velocity _SCALAR_KEYS _unpack_scalars",
            np=np, jax=jax, jnp=jnp,
        )
        self._plans = {}

    def solve(self, model, v0, steps=None, every=None):
        if model != "exponax":
            raise ValueError("Only the forward/kolmogorov Exponax endpoint is supported")
        return self.plan(_field(v0).shape[0], steps, every).solve(v0)

    def plan(self, n, steps=None, every=None):
        """Build fixed device arrays once. JIT compilation occurs on first run."""
        if not _positive(n) or n % 2:
            raise ValueError("Expected a positive even resolution")
        n = int(n)
        cfg = dict(self.native._cfg)
        dt = cfg.pop("dt") * cfg.pop("N") / n
        cfg.pop("grids")
        if every is None:
            every = round(self.native.k.HORIZON_TIMES[0] / dt)
        if steps is None and _positive(every):
            steps = every * len(self.native.k.HORIZON_TIMES)
        if not all(map(_positive, (steps, every))) or steps % every:
            raise ValueError("Require positive integer steps divisible by positive integer every")
        key = n, int(steps), int(every)
        if key not in self._plans:
            dummy = np.zeros((n, n, 1, 2), dtype=np.float32)
            inputs = self.native._inputs("exponax", dummy, dt=dt, steps=int(steps),
                                         snapshot_every=int(every), **cfg)
            defaults = self.native._models["exponax"][1]
            params = self._api._unpack_scalars({**defaults, **inputs})
            with jax.default_device(self.native.device):
                fn = _make_run(self._api, params)
            self._plans[key] = Plan(*key, params["dt"], self.native.device, fn)
        return self._plans[key]


def _make_run(api, params):
    import equinox as eqx
    import exponax as ex

    n = params["v0"].shape[0]
    dt, extent = params["dt"], params["domain_extent"]
    every = params["snapshot_every"]
    count = params["steps"] // every
    if params["kolmogorov_forcing"] or params["forcing"] is None or params["order"] != 2:
        raise ValueError("Expected Mosaic's prescribed force and ETDRK2")
    rate = params["drag"] - params["linear_drag"]

    @eqx.filter_jit
    def build(force):
        # Keep the pinned stepper's ETD coefficient construction and de-aliasing.
        engine = ex.stepper.KolmogorovFlowVorticity(
            num_spatial_dims=2, num_points=n, injection_scale=0.0,
            dt=dt, domain_extent=extent, diffusivity=params["viscosity"],
            drag=rate, order=params["order"],
        )
        f = force[:, :, 0, :]
        drive = jnp.fft.rfft2(-api._velocity_to_vorticity(f, extent))
        engine = eqx.tree_at(lambda s: s._integrator._nonlinear_fun.injection,
                             engine, drive.astype(jnp.complex64))
        return engine, f.mean(axis=(0, 1), keepdims=True)

    engine, f_mean = jax.block_until_ready(build(params["forcing"]))

    def step(qhat, _):
        return engine.step_fourier(qhat).astype(qhat.dtype), None

    def chunk(qhat, _):
        updated, _ = jax.lax.scan(step, qhat, None, length=every)
        return updated, updated

    @jax.jit
    def run(v0):
        if v0.shape != (n, n, 1, 2) or v0.dtype != jnp.float32:
            raise ValueError(f"Expected float32 velocity of shape {(n, n, 1, 2)}")
        velocity = v0[:, :, 0, :]
        mean0 = velocity.mean(axis=(0, 1), keepdims=True)
        q = -api._velocity_to_vorticity(velocity - mean0, extent)
        initial = ex.fft(q, num_spatial_dims=2)
        _, outputs = jax.lax.scan(chunk, initial, None, length=count)

        def restore(qhat, t):
            qt = ex.ifft(qhat, num_spatial_dims=2, num_points=n)
            growth = jnp.exp(rate * t)
            gain = jnp.where(rate == 0, t, (growth - 1.0) / jnp.where(rate == 0, 1.0, rate))
            mean = mean0 * growth + f_mean * gain
            v = api._vorticity_to_velocity(-qt, extent)
            return (v + mean)[:, :, None, :]

        return jax.vmap(restore)(outputs, dt * every * jnp.arange(1, count + 1))

    return run
