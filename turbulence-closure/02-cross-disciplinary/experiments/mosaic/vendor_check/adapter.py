"""Pinned, in-process adapters for Mosaic's ns-grid forward/kolmogorov."""

from __future__ import annotations

import math
import threading
import time
import warnings
from contextvars import ContextVar
from importlib.metadata import version
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from ._pinned import CORE, PROBLEM, SOLVERS, load_verified

_MODELS = {
    "exponax": "_velocity_to_vorticity _vorticity_to_velocity exponax_fwd _SCALAR_KEYS",
    "jax-cfd": "cfd_fwd",
}


def _field(x, *, n=None, frames=None):
    """Require materialized, canonical host velocities. Never cast solver outputs."""
    if not isinstance(x, np.ndarray) or x.dtype != np.float32:
        raise TypeError("Expected a host float32 numpy.ndarray")
    if x.ndim != (4 if frames is None else 5):
        raise ValueError(f"Unexpected velocity rank for shape {x.shape}")
    if n is None:
        n = x.shape[0 if frames is None else 1]
    shape = (n, n, 1, 2)
    if frames is not None:
        shape = (frames, *shape)
    if x.shape != shape or n < 2 or n % 2:
        raise ValueError(f"Expected even-resolution velocity shape {shape}, got {x.shape}")
    return x


class Mosaic:
    """Verified sources, JAX host-side harness, and native JIT solver endpoints.

    No I/O on trajectory data. A caller supplies every field explicitly.
    prepare() and solve() require the Tesseract dependency pins; scoring does not.
    """

    def __init__(self, upstream):
        self.sources = load_verified(upstream)
        if jax.config.x64_enabled:
            raise RuntimeError("Set JAX_ENABLE_X64=0 before starting this process")
        self.device = jax.devices()[0]
        self.cpu = jax.devices("cpu")[0]
        self._models = {}
        self._truth = ContextVar("in_memory_mosaic_truth")
        self._local = threading.local()
        numerical = dict(np=np, jax=jax, jnp=jnp)
        self._util = self.sources[f"{CORE}/utils.py"].definitions(
            "l2_error_rel fixed_cfl_dt_steps end_time", **numerical
        )
        runner = self.sources[f"{CORE}/runner.py"].definitions(
            "get_last_apply_error _apply_tesseract_with_deadline safe_apply_with_state",
            _tl=self._local, print_warn=warnings.warn, MOSAIC_TESSERACT_TIMEOUT=1200.0,
            apply_tesseract=lambda endpoint, inputs: endpoint(inputs), **numerical,
        )
        # The kernel decorator only registers metadata with the CLI.
        self.k = self.sources[f"{PROBLEM}/kolmogorov.py"].definitions(
            """DOMAIN_EXTENT WAVENUMBER AMPLITUDE DRAG VISCOSITY COARSE_N COARSE_DT
               FORWARD_GRIDS HORIZON_TIMES DIVERGED_ERROR FORCING_PHYSICS
               GROUND_TRUTH_SEEDS INITIAL_N cell_centers forcing_field laminar_velocity
               laminar_reference rest _wavenumbers resample capped_error initial_state _rollout_errors
               _check_ground_truth _seconds_per_time forward min_refinement_order""",
            time=time, l2_error_rel=self._util.l2_error_rel,
            kernel=lambda **kwargs: (lambda fn: fn), active_solvers=None,
            load_ground_truth=lambda domain: self._truth.get(),
            safe_apply_with_state=runner.safe_apply_with_state,
            get_last_apply_error=runner.get_last_apply_error, **numerical,
        )
        self._physics = self.sources[f"{PROBLEM}/physics.py"].definitions(
            "_periodic_inputs make_inputs", forcing_field=self.k.forcing_field,
            fixed_cfl_dt_steps=self._util.fixed_cfl_dt_steps,
            cylinder=self.sources[f"{PROBLEM}/cylinder.py"].definitions("T_END"),
            **numerical,
        )
        with jax.default_device(self.cpu):
            cfg, overrides, self._gates = self.sources[f"{PROBLEM}/config.py"].config(self.k, jnp)
        self._cfg = cfg["forward/kolmogorov"]
        self._laminar = cfg["forward/kolmogorov_laminar"]
        self._specs = {
            "exponax": SimpleNamespace(input_overrides={}),
            "jax-cfd": SimpleNamespace(input_overrides=overrides),
        }
        self._board = self.sources["docs/scripts/scoreboard.py"].definitions(
            "_finite cost_to_error SETUPS", math=math
        )
        setup = next(s for s in self._board.SETUPS if s["key"] == "ns-2d-kolmogorov")
        self.target = setup["accuracy_cost"]["error"]

    def prepare(self, model):
        """Import the pinned solver and extract its original decorated apply function."""
        if model not in _MODELS:
            raise ValueError(f"Expected one of {tuple(_MODELS)}, got {model!r}")
        if model in self._models:
            return
        pins = {"jax": "0.10.0", "jaxlib": "0.10.0", "equinox": "0.13.8",
                model: "0.2.0" if model == "exponax" else "0.2.1"}
        for name, expected in pins.items():
            if version(name) != expected:
                raise RuntimeError(f"Mosaic solver requires {name}=={expected}, got {version(name)}")
        import equinox as eqx

        if model == "exponax":
            import exponax as ex
            library = dict(ex=ex)
        else:
            import jax_cfd.base as cfd
            library = dict(cfd=cfd)
        source = self.sources[f"{SOLVERS}/{model}/tesseract_api.py"]
        endpoint = source.definitions(
            _MODELS[model] + " apply_jit _unpack_scalars apply",
            np=np, eqx=eqx, jax=jax, jnp=jnp, **library,
        )
        self._models[model] = (endpoint.apply, source.defaults(np))

    def _inputs(self, model, v0, **physics):
        # The upstream harness uses jax[cpu]. Hand the endpoint host arrays, as
        # it would receive after transport; in particular no GPU scalar readback.
        with jax.default_device(self.cpu):
            values = self._physics.make_inputs(self._specs[model], v0, **physics)
            return {k: np.asarray(v) if isinstance(v, jax.Array) else v
                    for k, v in values.items()}

    def _apply(self, model, inputs):
        apply, defaults = self._models[model]
        # Only the .model_dump() call in upstream apply needs an input object.
        schema = SimpleNamespace(model_dump=lambda: {**defaults, **inputs})
        with jax.default_device(self.device):
            out = apply(schema)
            jax.block_until_ready(out)
            key = "snapshots" if "snapshot_every" in inputs else "result"
            field = np.asarray(jax.device_get(out[key]))
        if key == "result":
            return {key: _field(field, n=inputs["v0"].shape[0])}
        frames = inputs["steps"] // inputs["snapshot_every"]
        return {key: _field(field, n=inputs["v0"].shape[0], frames=frames)}

    def laminar(self, model, n):
        """One analytic forward/kolmogorov_laminar control; final field and error."""
        self.prepare(model)
        cfg = dict(self._laminar)
        if n not in cfg.pop("N"):
            raise ValueError("Use a configured laminar control grid")
        v0 = self.k.rest(n)
        inputs = self._inputs(model, v0, **cfg)
        field = self._apply(model, inputs)["result"]
        time_end = self._util.end_time(inputs)
        with jax.default_device(self.cpu):
            ref = self.k.laminar_reference(
                v0, time_end, inputs["domain_extent"], cfg["nu"],
                cfg["forcing_wavenumber"], cfg["forcing_amplitude"], cfg["linear_drag"],
            )
            error = self._util.l2_error_rel(field, ref)
        return field, error

    def solve(self, model, v0, steps=None, every=None):
        """One continuous native rollout. Returns synchronized host snapshots."""
        self.prepare(model)
        n = _field(v0).shape[0]
        cfg = dict(self._cfg)
        dt = cfg.pop("dt") * cfg.pop("N") / n
        cfg.pop("grids")
        if every is None:
            every = round(self.k.HORIZON_TIMES[0] / dt)
        if steps is None:
            steps = every * len(self.k.HORIZON_TIMES)
        if not all(isinstance(i, (int, np.integer)) and not isinstance(i, bool) and i > 0
                   for i in (steps, every)):
            raise ValueError("Require positive integer steps and every")
        if steps % every:
            raise ValueError("every must divide steps")
        inputs = self._inputs(model, v0, dt=dt, steps=int(steps),
                              snapshot_every=int(every), **cfg)
        return self._apply(model, inputs)["snapshots"]

    def initial(self, initial128, n):
        """The official initial_state path, with an in-memory single-field binding."""
        _field(initial128, n=self.k.INITIAL_N)
        s = self.k.GROUND_TRUTH_SEEDS[0]
        with jax.default_device(self.cpu):
            return self.k.initial_state({f"initial_{s}": initial128}, s, n)

    def resample(self, field, n):
        with jax.default_device(self.cpu):
            return np.asarray(self.k.resample(_field(field), n))

    def score(self, snapshots, targets):
        """Score already materialized snapshots. Replay overhead is not run time."""
        times, n = self.k.HORIZON_TIMES, self.k.COARSE_N
        _field(targets, n=n, frames=len(times))
        grid = n if snapshots is None else _field(snapshots, frames=len(times)).shape[1]
        self._local.last_apply_error = None
        with jax.default_device(self.cpu):
            record = self.k._rollout_errors(
                lambda *args: snapshots, None, self.k.COARSE_DT * n / grid, times,
                [np.asarray(self.k.resample(t, n)) for t in targets], n,
            )
        return {key: record[key] for key in ("errors", "failure")}

    def forward(self, model, truth, *, grids=None):
        """Native forward kernel, returning its metrics subdict; no reference file I/O."""
        self.prepare(model)
        k = self.k
        if tuple(truth["horizon_times"]) != k.HORIZON_TIMES:
            raise ValueError("Unexpected horizon times")
        for s in k.GROUND_TRUTH_SEEDS:
            _field(truth[f"initial_{s}"], n=k.INITIAL_N)
            _field(truth[f"truth_{s}"], n=k.COARSE_N, frames=len(k.HORIZON_TIMES))
        phys = dict(self._cfg)
        if grids is not None:
            phys["grids"] = tuple(grids)
            if not (k.COARSE_N in phys["grids"] and max(phys["grids"]) > k.COARSE_N):
                raise ValueError("forward order needs grid 64 and a finer grid")
        ctx = SimpleNamespace(phys=phys, name=model, cfg=SimpleNamespace(name="ns-grid"),
                              make_inputs=self._inputs)
        token = self._truth.set(truth)
        try:
            with jax.default_device(self.cpu):
                return k.forward(lambda values: self._apply(model, values), ctx)["metrics"]
        finally:
            self._truth.reset(token)

    def seconds_per_time(self, per_seed):
        return self.k._seconds_per_time(per_seed, self.k.HORIZON_TIMES[-1])

    def check(self, metrics):
        """Official forward/kolmogorov gate: None or (status, reason)."""
        summary = SimpleNamespace(metrics_by_pval={"": metrics})
        for gate in self._gates:
            issue = gate(summary)
            if issue is not None:
                return issue
        return None

    def cost(self, metrics_dict):
        """Official scoreboard entries, indexed by the caller's solver labels."""
        rows = [{"solver": label, "metrics": m} for label, m in metrics_dict.items()]
        return self._board.cost_to_error({"results": rows}, self.target)
