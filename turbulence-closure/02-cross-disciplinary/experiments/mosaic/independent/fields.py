"""Independent real Dirichlet reconstruction and a separately pinned official FP32 path."""

import ast
from functools import lru_cache
from hashlib import sha256
import __future__
import math
import os
from types import SimpleNamespace

import numpy as np
from contract import (PROBLEM, GRIDS, SEEDS, SOLVERS, BASES, HERE, METHODS, TRIALS, digest, gate,
                      identity, name, read, require)


@lru_cache(maxsize=16)
def projection(n, m):
    """Real interpolation at cell centers, with both Nyquists excluded on transfer."""
    if n == m:
        return np.eye(n)
    # D_L(2pi*x) = sin((2L+1)*pi*x)/sin(pi*x). The rows are target cells.
    x = (np.arange(m)[:, None]+.5)/m - (np.arange(n)+.5)/n
    count = min(n, m)-1
    return (count/n)*np.sinc(count*x)/np.sinc(x)


def project(field, m):
    n = field.shape[0]
    if n == m:
        return field.astype(np.float64)
    q = projection(n, m)
    channels = field[:, :, 0].transpose(2, 0, 1).astype(np.float64)
    return np.moveaxis((q @ channels) @ q.T, 0, -1)[:, :, None, :]


def norm(x):
    return float(np.sqrt(np.sum(np.square(x, dtype=np.float64), dtype=np.float64)))


def double_error(prediction, target):
    return min(2., norm(prediction.astype(np.float64)-target)/(norm(target)+1.e-30))


class Official:
    """Extract only the pinned upstream transforms, scalar norm, and periodic input recipe."""

    def __init__(self, root, pins):
        require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and
                os.environ.get("JAX_PLATFORMS") == "cpu", "require a CPU-only process")
        import jax
        import jax.numpy as jnp
        import jaxlib
        require(jax.__version__ == jaxlib.__version__ == "0.12.1" and not jax.config.x64_enabled,
                "require official JAX CPU 0.12.1 in FP32 mode")
        require(all(d.platform == "cpu" for d in jax.devices()), "non-CPU execution")
        self.scope = dict(np=np, jax=jax, jnp=jnp, math=math)
        self.version = jax.__version__

        def tree(rel):
            payload = (root/rel).read_bytes()
            require(sha256(payload).hexdigest() == pins["upstream"][rel], ("upstream SHA", rel))
            return ast.parse(payload, filename=str(root/rel)).body

        def take(rel, names, env):
            selected = []
            wanted = set(names.split())
            for node in tree(rel):
                if isinstance(node, ast.FunctionDef):
                    key = node.name
                elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                    key = node.targets[0].id
                else:
                    continue
                if key in wanted:
                    selected.append(node)
                    wanted.remove(key)
            require(not wanted, ("missing function", rel, wanted))
            exec(compile(ast.Module(selected, []), str(root/rel), "exec",
                         __future__.annotations.compiler_flag), env)

        take("mosaic/benchmarks/core/utils.py", "l2_error_rel fixed_cfl_dt_steps", self.scope)
        take(f"{PROBLEM}/kolmogorov.py",
             "DOMAIN_EXTENT WAVENUMBER AMPLITUDE DRAG VISCOSITY COARSE_N COARSE_DT FORWARD_GRIDS "
             "INITIAL_N GROUND_TRUTH_SEEDS HORIZON_TIMES DIVERGED_ERROR _seconds_per_time "
             "min_refinement_order _wavenumbers resample cell_centers forcing_field",
             self.scope)
        expected = dict(DOMAIN_EXTENT=2*np.pi, WAVENUMBER=4, AMPLITUDE=1., DRAG=.1, VISCOSITY=.002,
                        COARSE_N=64, COARSE_DT=.01, FORWARD_GRIDS=GRIDS, INITIAL_N=128,
                        GROUND_TRUTH_SEEDS=SEEDS, HORIZON_TIMES=(1., 2., 3., 4.), DIVERGED_ERROR=2.)
        require(all(self.scope[k] == v for k, v in expected.items()), "Mosaic constants")
        take("docs/scripts/scoreboard.py", "SETUPS _finite cost_to_error", self.scope)
        task, = [q["accuracy_cost"] for q in self.scope["SETUPS"] if q["key"] == "ns-2d-kolmogorov"]
        require(task == dict(experiment="forward/kolmogorov", error=.1), "accuracy target")
        take(f"{PROBLEM}/physics.py", "_periodic_inputs", self.scope)
        config = tree(f"{PROBLEM}/config.py")
        exp, = [v.value for v in config if isinstance(v, ast.Expr) and isinstance(v.value, ast.Call)
                and v.value.args and getattr(v.value.args[0], "value", None) == task["experiment"]]
        test, = [v.value for v in exp.keywords if v.arg == "status_check"]
        require(ast.unparse(test) == "[kolmogorov.min_refinement_order(0.8)]", "order gate")
        override, = [v.value for v in config if isinstance(v, ast.Assign)
                     and ast.unparse(v.targets[0]) == "_SOLVERS['jax_cfd'].input_overrides"]
        self.override = eval(compile(ast.Expression(override), "config.py", "eval"), {"jnp": jnp})
        self.unpacks = {}
        self.defaults = {}
        for m in BASES:
            src = f"mosaic/tesseracts/navier-stokes-grid/{m}/tesseract_api.py"
            env = {"np": np}
            take(src, "_unpack_scalars" + (" _SCALAR_KEYS" if m == "exponax" else ""), env)
            self.unpacks[m] = env["_unpack_scalars"]
            fields, = [v for v in tree(src) if isinstance(v, ast.ClassDef) and v.name == "InputSchema"]
            defaults = {}
            for v in fields.body:
                if isinstance(v, ast.AnnAssign):
                    kw = {k.arg: k.value for k in v.value.keywords}
                    if "default" in kw:
                        val = ast.literal_eval(kw["default"])
                    else:
                        val = eval(compile(ast.Expression(kw["default_factory"]), src, "eval"), env)()
                    defaults[v.target.id] = val
            self.defaults[m] = defaults

    def resample(self, v, n):
        return np.asarray(self.scope["resample"](v, n))

    def rules(self, stats, clocks):
        """Cross-check our own aggregation against the exact registered Mosaic helpers."""
        metrics, timing, checks, costs = stats
        gate = self.scope["min_refinement_order"](.8)
        for key in SOLVERS:
            summary = SimpleNamespace(metrics_by_pval={"": metrics[key]})
            require((gate(summary) is None) == checks[key], ("upstream gate", key))
        gap = 0.
        for r in TRIALS:
            items = []
            for key in SOLVERS:
                runs = []
                for row in metrics[key]["runs"]:
                    n = row["grid"]
                    seeds = [dict(s, seconds=clocks[key, n, s["seed"]][r]) for s in row["per_seed"]]
                    value = self.scope["_seconds_per_time"](seeds, 4.)
                    require(value == timing[key, n]["normalized"][r], ("official timing", key, n, r))
                    runs.append(dict(row, per_seed=seeds, seconds_per_time=value))
                items.append(dict(solver=key, metrics=dict(metrics[key], runs=runs)))
            table = self.scope["cost_to_error"]({"results": items}, .1)
            for key in SOLVERS:
                entry, ours = table[key], costs[key][r]
                require(entry["state"] == ours["state"] and entry.get("best") == ours.get("best")
                        and list(entry.get("grids", [])) == ours.get("grids", []),
                        ("official interpolation state", key, r))
                if "seconds" in entry:
                    gap = max(gap, abs(entry["seconds"]/ours["seconds"]-1.))
        require(gap < 3.e-12, ("official interpolation tolerance", gap))
        return dict(gates=len(SOLVERS), timings=len(TRIALS)*len(SOLVERS)*len(GRIDS),
                    cost_entries=len(TRIALS)*len(SOLVERS), max_cost_relative_gap=gap)

    def error(self, x, t):
        return min(2., self.scope["l2_error_rel"](x, t)) if np.isfinite(x).all() else 2.

    def arguments(self, x):
        """Reconstruct the registered host-side numeric arguments without dispatching a solver."""
        n = len(x)
        h, every = .64/n, 25*n//16
        raw = self.scope["_periodic_inputs"](x, nu=.002, dt=h, steps=4*every, linear_drag=.1,
                                             forcing_wavenumber=4, forcing_amplitude=1.,
                                             snapshot_every=every)
        forcing = np.asarray(raw["forcing"])
        require(forcing.shape == x.shape and forcing.dtype == np.float32, "force format")
        axis = 2*np.pi*(np.arange(n)+.5)/n
        analytic = np.sin(4*axis)
        force_gap = float(np.max(abs(forcing[:, :, 0, 0]-analytic)))
        require(force_gap < 1e-7 and np.all(forcing[..., 1] == 0), ("force sign or axis", n))
        curl = -4j*np.mean(forcing[0, :, 0, 0]*np.exp(-8j*np.pi*np.arange(n)/n))
        mode_gap = float(abs(curl+2*np.exp(4j*np.pi/n)))
        require(mode_gap < 1e-6, "analytic vs sampled forcing phase")
        for m in BASES:
            values = {**self.defaults[m], **raw, **(self.override if m == "jax-cfd" else {})}
            data = {k: np.asarray(v) if hasattr(v, "shape") else v for k, v in values.items()}
            args = self.unpacks[m](data)
            require(identity(args["v0"]) == identity(x) and args["domain_extent"] == 2*np.pi,
                    ("reconstructed IC or box", m, n))
            require(args["steps"] == 4*every and args["snapshot_every"] == every and
                    args["dt"] == float(np.float32(h)) and args["viscosity"] == float(np.float32(.002))
                    and args["linear_drag"] == float(np.float32(.1)), ("physics", m, n))
            if m == "jax-cfd":
                require(args["density"] == 1 and args["inner_steps"] == 1, "MAC overrides")
            else:
                require(args["order"] == 2 and not args["kolmogorov_forcing"] and args["drag"] == 0,
                        "Exponax forcing or order")
        return dict(dt=h, dt_after_float32=float(np.float32(h)), every=every, steps=4*every,
                    velocity_force_linf=force_gap, curl_mode_gap=mode_gap,
                    forcing_digest=identity(forcing))


def check_array(a, shape, tag):
    require(a.shape == shape and a.dtype == np.float32, ("invalid FP32 velocity", tag))


def discrepancy(official, double):
    gap = norm(official.astype(np.float64)-double)/max(norm(double), 1e-24)
    require(gap < 6e-6, ("independent interpolation mismatch", gap))
    return gap


@lru_cache(maxsize=4)
def frequencies(n):
    k = np.arange(n)
    k[k >= n//2] -= n
    x, y = k[:, None], k[None, :]
    return x, y, np.maximum(abs(x), abs(y)), np.maximum(1, x*x+y*y)


def spectrum(v):
    a = v[:, :, 0].astype(np.float64)
    u, w = np.fft.fft2(a, axes=(0, 1), norm="forward").transpose(2, 0, 1)
    x, y, layer, q = frequencies(len(v))
    power = abs(u)**2+abs(w)**2
    gradient = abs(x*u+y*w)**2/q
    return np.array([u[0, 0].real, w[0, 0].real]), layer, power, gradient


def initial_characteristics(v):
    """Diagnostics only. Estimate the input changes implied by each discretization."""
    mean, layer, power, gradient = spectrum(v)
    norm0 = float(np.sqrt(power.sum()))
    require(norm0 > 0., "unexpected zero initial velocity")
    masked = {}
    for factor in (4, 5, 6):
        cutoff = (len(v)*factor//4-1)//3
        keep = layer <= cutoff
        residual = power[~keep].sum()+gradient[keep].sum()
        masked[factor] = dict(cutoff=cutoff, relative_removed=float(np.sqrt(residual)/norm0))
    x = v[:, :, 0].astype(np.float64)
    centered = np.empty_like(x)
    for i in (0, 1):
        face = .5*(x[..., i]+np.roll(x[..., i], -1, axis=i))
        centered[..., i] = .5*(face+np.roll(face, 1, axis=i))
    return dict(mean=mean.tolist(), rms_speed=norm0, mean_fraction=norm(mean)/norm0,
                mac_roundtrip=norm(centered-x)/norm(x), custom_projection=masked)


def solution_characteristics(v, m, t, initial, observed):
    """Infer simple implementation fingerprints, without scoring or rejecting a method."""
    mean, layer, power, gradient = spectrum(v)
    n = len(v)
    peak = initial["rms_speed"]
    expected = np.exp(-.1*t)*np.asarray(initial["mean"])
    keep = (n*METHODS.get(m, (5,))[0]//4-1)//3
    scale = max(1.e-30, float(np.sqrt(power.sum())))
    values = dict(mean_decay_gap=norm(mean-expected)/peak,
                  longitudinal_rel=float(np.sqrt(gradient.sum())/scale),
                  above_cutoff_rel=float(np.sqrt(power[layer > keep].sum())/scale))
    row = observed.setdefault(m, {}).setdefault(n, dict(cutoff=keep, finite_before_failure=0))
    row["finite_before_failure"] += 1
    for key, value in values.items():
        row[key] = max(row.get(key, 0.), value)


def replay(bundle, pins, header, files, outputs):
    gate(bundle)
    api = Official(bundle.source, pins)
    require(digest(bundle.reference) == bundle.expected_reference, "wrong reference SHA-256")
    budget = read(HERE/"synthetic_budget.json")
    require(budget["synthetic"] and budget["jax"] == "0.10.0", "synthetic input trace")
    inputs, fingerprints = {}, {}
    verified = {}
    targets = {}
    limits = dict(initial_relative=0., coarse_relative=0., raw_to_fp64_error=0.,
                  packed_to_fp64_error=0.)
    failures = []
    with np.load(bundle.reference, allow_pickle=False) as src:
        require(np.array_equal(src["horizon_times"], np.arange(1, 5)), "unexpected horizons")
        for s in SEEDS:
            initial, target = src[f"initial_{s}"], src[f"truth_{s}"]
            check_array(initial, (128, 128, 1, 2), ("initial", s))
            check_array(target, (4, 64, 64, 1, 2), ("target", s))
            require(np.isfinite(initial).all() and np.isfinite(target).all()
                    and all(norm(t) > 0 for t in target), "nonfinite or zero target")
            targets[s] = target
            ids = header["ids"][str(s)]
            require(identity(initial) == ids["raw"] and set(ids["grids"]) == set(map(str, GRIDS)),
                    ("initial inventory", s))
            for n in GRIDS:
                cache = bundle.cache/f"v0-{n}-{s}.npy"
                entry = ids["grids"][str(n)]
                require(digest(cache) == entry["file"], ("initial file SHA", s, n))
                saved = np.load(cache, allow_pickle=False)
                check_array(saved, (n, n, 1, 2), ("initial", n, s))
                require(identity(api.resample(initial, n)) == identity(saved) == entry["array"],
                        ("upstream initial mismatch", n, s))
                rel = discrepancy(saved, project(initial, n))
                limits["initial_relative"] = max(rel, limits["initial_relative"])
                args = api.arguments(saved)
                require(verified.setdefault(n, args) == args, "force differs by seed")
                inputs.setdefault(n, {})[s] = initial_characteristics(saved)
                for model, trace in budget["traces"][str(n)]["upstream"].items():
                    require(args["forcing_digest"] == trace["force_sha256"] and
                            all(args[k] == trace[k] for k in ("every", "steps")),
                            ("solver vs host input reconstruction", n, model))

    scores, auxiliary = {}, {}
    for m in SOLVERS:
        for n in GRIDS:
            for s in SEEDS:
                f = name(m, n, s)
                path = bundle.cache/f
                require(digest(path) == files[f], ("raw file SHA", f))
                raw = np.load(path, allow_pickle=False)
                check_array(raw, (4, n, n, 1, 2), f)
                require(outputs[m, n, s] == (identity(raw), bool(np.isfinite(raw).all())),
                        ("clock versus raw output", f))
                frames = np.stack([api.resample(x, 64) for x in raw])
                exact, double = [], []
                failure = None
                for i, (z, w, t) in enumerate(zip(raw, frames, targets[s], strict=True), 1):
                    if not np.isfinite(z).all() and failure is None:
                        failure = f"solver output is not finite at t = {i}"
                        failures.append(dict(solver=m, grid=n, seed=s, first_bad=i))
                    if failure is not None:
                        exact.append(2.)
                        double.append(2.)
                        continue
                    solution_characteristics(z, m, i, inputs[n][s], fingerprints)
                    independent = project(z, 64)
                    limits["coarse_relative"] = max(limits["coarse_relative"], discrepancy(w, independent))
                    e, hi, pack = api.error(w, t), double_error(independent, t), double_error(w, t)
                    limits["raw_to_fp64_error"] = max(limits["raw_to_fp64_error"], abs(e-hi))
                    limits["packed_to_fp64_error"] = max(limits["packed_to_fp64_error"], abs(e-pack))
                    exact.append(e)
                    double.append(hi)
                scores[m, n, s] = dict(errors=exact, failure=failure, id=identity(raw),
                                       coarse=identity(frames))
                auxiliary[m, n, s] = double
    require(limits["raw_to_fp64_error"] < 6e-6, ("FP64 independent error", limits))
    return scores, auxiliary, targets, dict(arguments=verified, max_difference=limits,
                                            failures=failures, official_jax=api.version,
                                            input_characteristics=inputs,
                                            output_characteristics=fingerprints)
