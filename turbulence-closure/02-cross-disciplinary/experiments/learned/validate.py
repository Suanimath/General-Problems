"""CPU only. Synthetic single-step checks. Clock tests use a dummy increment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = "highest"

import haiku as hk
import jax
import jax.numpy as jnp
import jax_cfd
import numpy as np
import checkpoint
import li
import reference

FP64 = jax.config.x64_enabled
TOL = 1e-11 if FP64 else 5e-6


def check(condition, name):
    if not condition:
        raise ValueError(name)


def difference(actual, reference_value, tolerance=TOL):
    observed = np.asarray(actual)
    diff = observed - reference_value
    error = float(np.linalg.norm(diff)/np.linalg.norm(reference_value))
    check(error <= tolerance and np.isfinite(error), ("relative error", error, tolerance))
    return {"relative_l2": error, "max_abs": float(np.abs(diff).max())}


def source_hash(root):
    h = hashlib.sha256()
    for f in sorted(root.rglob("*.py")):
        h.update(str(f.relative_to(root)).encode()+b"\0")
        h.update(f.read_bytes()+b"\0")
    return h.hexdigest()


def static_check(directory):
    with (directory / checkpoint.NAME).open("rb") as f:
        raw = f.read(checkpoint.SIZE+1)
    params = checkpoint.tensors(raw)
    for bad in (raw[:-1], raw[:430] + bytes([raw[430] ^ 1]) + raw[431:], b""):
        try:
            checkpoint.tensors(bad)
        except ValueError:
            continue
        raise ValueError("accepted bad data")
    check(sum(a.size for d in params.values() for a in d.values()) == 255096,
          "tensor count")
    return params


def analytic_and_native():
    w, exact, z = reference.sample()
    w256, _, _ = reference.sample(256)
    uv = np.asarray(li.make_encoder("coarse")(z[None]))
    a = li.make_encoder("native")(w256[None])
    z1 = li.observe(uv)
    check(np.max(np.abs(reference.divergence(uv[0]))) < 6*TOL, "MAC divergence")
    # Distinguish native input from a coarse-only observation. kx=47 aliases
    # on 64 but is absent in the permitted initial coarse band.
    high = reference.sample(256, ((47, 4, .02, .41),))[0]
    alias = li.make_encoder("native")((w256+high)[None])
    fold = float(np.linalg.norm(np.asarray(alias - a)))
    check(fold > 1., "native restriction failed to preserve a high-mode alias")
    # Check the native staggered restriction separately using fine face data.
    i, j = np.indices((256, 256))
    fg = np.stack(((i % 5)-j/11, (j % 7)-i/17))
    expected = np.stack((fg[0, 3::4, :].reshape(64, 64, 4).mean(2),
                         fg[1, :, 3::4].reshape(64, 4, 64).mean(1)))
    restricted = li.make_encoder("native_faces")(fg[None])
    return {
        "coarse_faces": difference(uv[0], exact),
        "native_faces": difference(a[0], exact),
        "fine_face_restriction": difference(restricted[0], expected),
        "observe_roundtrip": difference(z1[0], z),
        "high_mode_native_delta_l2": fold,
    }


def public_trajectory(cls):
    # Notebook transform with its original initial-frame selection. Return
    # both that sample and the state after its only advance.
    def f(pair):
        solver = cls()
        state = solver.encode(tuple(c[None] for c in pair))
        last, z = solver.trajectory(state, 1, 1, start_with_input=True,
                                    post_process_fn=solver.decode)
        return jnp.stack(solver.decode(last)), jnp.stack(z)[:, 0]
    return jax.jit(jax.vmap(hk.without_apply_rng(hk.transform(f)).apply,
                             in_axes=(None, 0)))


def one_step(params, p, modern):
    _, uv, z = reference.sample()
    x = li.make_encoder()(z[None])
    # Pair with rest for a closed-form sinusoidal forcing and diffusion test.
    faces = jnp.concatenate((x, jnp.zeros_like(x)), axis=0)
    secondary = {}
    if modern:
        try:
            li.make_step()
        except RuntimeError:
            pass
        else:
            raise ValueError("unexpected production version")
        # The implicit old Gin binding no longer works with @gin.register.
        missing = jax.jit(li._advance(li._build_model())).lower(p, faces)
        count = missing.as_text().count("stablehlo.convolution")
        check(count == 0, ("unexpected modern binding", count))
        secondary["omitted_convolutions_without_binding"] = 7-count
        cls = li._build_model(modern_binding=True)
        lowered = jax.jit(li._advance(cls)).lower(p, faces)
    else:
        cls = li._model()
        lowered = li.make_step().lower(p, faces)
    compiled = lowered.compile()
    counts = {
        "convolution": lowered.as_text().count("stablehlo.convolution"),
        "fft": sum(" fft(" in line for line in compiled.as_text().splitlines()),
    }
    check(counts == {"convolution": 7, "fft": 6}, counts)
    raw = np.asarray(compiled(p, faces))
    notebook, t0 = public_trajectory(cls)(p, faces)
    check(np.array_equal(np.asarray(t0), np.asarray(faces)), "notebook indexing")
    check(raw.dtype == np.dtype(li.real_dtype()), "precision changed")
    expected = reference.step(uv, params)
    k4 = 4*np.sin(2*reference.DH)**2/reference.DH**2
    shear = np.zeros_like(uv)
    shear[0] = reference.DT*np.sin(4*reference.DH*(np.arange(64)+.5))
    shear[0] /= 1 + reference.DT*.001*k4
    divergence = float(np.max(np.abs(reference.divergence(raw[0]))))
    check(divergence < 6*TOL, ("projection", divergence))
    # Without actually advancing more steps, compile the production clock
    # with two manufactured samples and inspect output metadata.
    block = jax.jit(li._block(10, True, li._advance(cls))) if modern else li.make_block(5)
    block.lower(p, faces, li.empty_stats(faces)).compile()
    if not modern:
        info = li.make_rollout(499, monitor=True).lower(p, z[None]).out_info
        check(info[0].shape == (1, 499, 64, 33), "rollout shape")
    return {
        **secondary,
        "independent_numpy": difference(raw[0], expected),
        "independent_increment": difference(raw[0]-uv, expected-uv, TOL*20),
        "notebook": difference(raw, np.asarray(notebook)),
        "rest_forcing": difference(raw[1], shear),
        "divergence_max_abs": divergence, "operators": counts,
        "ten_frame_block_compiled": True,
        "synthetic_step_sha256": checkpoint.digest(raw.tobytes()),
    }


def clock_test():
    check(abs(285*li.DT-2*li.H) < 1e-14 and li.step_count(499) == 71108,
          "archive interval")
    # No trained network in this test. The deterministic ramp independently
    # locates half-steps and exercises failure handling across boundaries.
    inc = np.zeros((4, 2, 64, 64))
    # An exact period-four wave avoids accumulated rounding in 428 additions.
    inc[0, 0] = np.tile((0., 1., 0., -1.), 16)
    inc[1, 0] = 10000/142.5
    inc[2, 1, 0, 0] = np.nan
    inc[3, 0] = 10000/285.5
    p = jnp.asarray(inc, dtype=li.real_dtype())
    faces = jnp.zeros_like(p)
    stats = li.empty_stats(faces)
    advance = lambda change, x: x + change
    odd = jax.jit(li._block(1, True, advance))
    two = jax.jit(li._block(2, True, advance))
    z1, end, d1 = odd(p, faces, stats)
    z2, last, d2 = two(p, end, d1)
    z = np.concatenate((np.asarray(z1), np.asarray(z2)), axis=1)
    check(int(d1["steps"]) == 143 and int(d2["steps"]) == 428
          and int(d2["frames"]) == 3, "clock")
    bad = d2["first_bad"].tolist()
    check(bad == [0, 143, 1, 286], ("first bad", bad))
    check(np.isposinf(float(d2["peak_speed2"][2]))
          and int(d1["first_bad"][3]) == 0 and float(d1["peak_speed2"][1])
          == float(d2["peak_speed2"][1]), "cumulative monitor")
    check(not np.any(np.asarray(last[1:])) and not np.any(z[1:3])
          and not np.any(z[3, 2]), "failed slots")
    wanted = np.asarray(li.observe(p[:1]))[0]*np.arange(1, 4)[:, None, None]*142.5
    return {"first_bad": bad, "steps": int(d2["steps"]),
            "half_step": difference(z[0], wanted),
            "integer_carry": difference(last[0], inc[0]*428., 0.)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--directory", type=Path, required=True)
    ap.add_argument("--modern", action="store_true")
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    code = "upstream" if args.modern else "ported"
    source = args.directory / code / "jax_cfd"
    check(jax.default_backend() == "cpu", "CPU only")
    check(Path(jax_cfd.__file__).resolve().parent == source.resolve(), "PYTHONPATH")
    check(jax_cfd.__version__ == ("0.2.1" if args.modern else "0.1.0"), "JAX-CFD")
    params = static_check(args.directory)
    p = li.device_params(params)
    result = {
        "synthetic_only": True, "jax_cfd": jax_cfd.__version__, "haiku": hk.__version__,
        "jax": jax.__version__, "backend": jax.default_backend(),
        "dtype": np.dtype(li.real_dtype()).name, "numpy": np.__version__,
        "python": sys.version.split()[0], "source_tree_sha256": source_hash(source),
        "checkpoint_sha256": checkpoint.SHA, "model_dt": checkpoint.DT,
        "input": analytic_and_native(), "step": one_step(params, p, args.modern),
        "dummy_clock": clock_test(),
    }
    text = json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2,
                      allow_nan=False) + "\n"
    print(text)
    if args.save:
        suffix = "64" if FP64 else "32"
        path = Path(__file__).parent / (code + suffix + ".json")
        path.write_text(text)
        if not args.modern and not FP64:
            manifest = json.dumps(checkpoint.manifest(params), indent=2) + "\n"
            path.with_name("tensors.json").write_text(manifest)


if __name__ == "__main__":
    main()
