"""Small deterministic checks for oracle.py. Reads only the two approved models."""
from argparse import ArgumentParser
import hashlib
import json
import pickletools
from pathlib import Path
import struct

import numpy as np

import oracle as o


def require(test, message):
    if not test:
        raise ValueError(message)


def layout(path, key, params):
    """Check literal C order, shapes, bytes and names before trusting the layout.

    No reconstruction, globals, reducers or memo lookups are executed.
    """
    sizes = {"lc": 751291, "epd": 2197724}
    digests = {"lc": "e303d3b72a5cca659299b2e5f4c27c899f64db777a81ecc573276697afd98836",
               "epd": "f230fba01f83fad88232e4df226f2b79d01f85ce0166698d9d0d97e790212d09"}
    with (path / (key.upper() + "_ckpt.pkl")).open("rb") as f:
        raw = f.read(sizes[key] + 1)
    require(len(raw) == sizes[key] and hashlib.sha256(raw).hexdigest() == digests[key], key)
    ops = [(op.name, v) for op, v, _ in pickletools.genops(raw)]
    sizes_by_tag = [(tag, layer[tag]) for layer in params.values() for tag in ("b", "w")]
    # Final two-channel bias and scalar dt both occupy eight bytes.
    blobs = [i for i, (name, value) in enumerate(ops)
             if name.endswith("BINBYTES") and len(value) > 1]
    require(ops[blobs.pop()] == ("SHORT_BINBYTES", struct.pack("<d", o.DT)), "bad dt")
    require([s for name, s in ops if name == "BINUNICODE" and s.startswith("modular_step_model/")]
            == list(params), "module order")
    require(("BINUNICODE", "f4") in ops and ("BINUNICODE", "<") in ops, "dtype")
    for (kind, arr), i in zip(sizes_by_tag, blobs, strict=True):
        require(ops[i-1][0] == "NEWFALSE" and arr.dtype.str == "<f4"
                and arr.tobytes(order="C") == ops[i][1], "C-order data mismatch")
        shape = [("BININT1", n) for n in arr.shape]
        if kind == "b":
            expected = [("MARK", None), ("BININT1", 1)] + shape + [("TUPLE1", None)]
        else:
            expected = [("MARK", None), ("BININT1", 1), ("MARK", None)] + shape + [("TUPLE", None)]
        require(any(ops[j:j+len(expected)] == expected for j in range(i-35, i)),
                "literal shape mismatch")
    return dict(weights=digests[key], count=len(blobs), parameters=sum(a.size for _, a in sizes_by_tag),
                mac=o.MAC[key])


def alternative_flux(c, a, j):
    up = np.roll(c, -1, j)
    lo = np.where(a > 0, c, up)
    hi = .5 * ((1 + a/14) * c + (1 - a/14) * up)
    num = np.where(a > 0, c - np.roll(c, 1, j), np.roll(up, -1, j) - up)
    ratio = np.maximum(num / np.where(up != c, up - c, 1.), 0.)
    return a * (lo + 2 * ratio/(1 + ratio) * (hi - lo))


def curl(v):
    return (np.roll(v[1], -1, 0) - v[1] - np.roll(v[0], -1, 1) + v[0]) / o.DH


def lap(u):
    return sum(np.roll(u, i, j) - u for i in (-1, 1) for j in (-2, -1)) / o.DH**2


def physics(faces):
    errors = {}
    def record(label, value):
        errors[label] = max(errors.get(label, 0.), float(abs(value).max()))

    for v in faces.astype(float):
        d = o.diagnose(v)
        record("gradient_energy", d["grad_rms"]**2 - d["div_rms"]**2 - np.mean(curl(v)**2))
        for c in v:
            for j in (0, 1):
                a = v[j]
                record("limiter", o._flux(c, a, j) - alternative_flux(c, a, j))
        t = o.transport(v)
        record("transport_mean", t.mean(axis=(1, 2)))
        rhs = v + o.DT * (t + o.forcing(v))
        u = o.base(v)
        record("base_divergence", o.diagnose(u)["div_rms"])
        residual = u - o.DT * .001 * lap(u) - rhs
        record("curl_residual", curl(residual))
        record("mean_residual", residual.mean(axis=(1, 2)))
    f = o.forcing(np.zeros_like(faces[0], dtype=float))
    scale = 1.2
    exact = (scale + o.DT * (1 - .1 * scale)) * f
    exact /= 1 + o.DT * .001 * (2 / o.DH * np.sin(2*o.DH))**2
    record("shear", o.base(scale * f) - exact)
    require(max(errors.values()) < 1e-11, errors)
    return errors


def convolution(layers):
    # Independent contraction over a small wrapped grid. Check both rates.
    rng = np.random.default_rng(4073)
    err = 0.
    for layer in layers:
        w = layer["w"]
        f = rng.uniform(-.3, .3, (7, 9, w.shape[2]))
        for rate in (1, 2):
            p = rate * (w.shape[0] // 2)
            padded = np.pad(f, ((p, p), (p, p), (0, 0)), mode="wrap")
            windows = np.lib.stride_tricks.sliding_window_view(padded, (p*2+1,)*2, (0, 1))
            ref = np.einsum("xycij,ijcd->xyd", windows[..., ::rate, ::rate], w) + layer["b"]
            err = max(err, float(np.max(abs(o.correlate(f, layer, rate) - ref))))
    require(err < 1.e-11, "convolution mismatch")
    return err


def checks(path):
    f = o.synthetic()
    out = dict(numpy=np.__version__, order=o.CASES, dt=o.DT,
               faces_sha256=hashlib.sha256(f.tobytes()).hexdigest(), checks=physics(f))
    for k in o.KEYS:
        params = o.pinned(path, k)
        info = layout(path, k, params)
        info["conv_inf"] = convolution(o._layers(k, params))
        y = o.step(k, f, params)
        # Same forcing under a 16-site translation in y. Verify wrap, single
        # versus batched API, and independence from dictionary insertion order.
        shift = lambda a: np.roll(a, (9, 16), (-2, -1))
        translated = o.step(k, shift(f[1]), dict(reversed(params.items())))
        info["translation_inf"] = float(np.max(abs(translated - shift(y[1]))))
        require(info["translation_inf"] < 1.e-11, "translation mismatch")
        info["relative_divergence"] = o.diagnose(y)["ratio"].tolist()
        info["delta_rms"] = np.sqrt(np.mean((y - f)**2, axis=(1, 2, 3))).tolist()
        out[k] = info
    return out


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--weights", required=True, type=Path)
    cfg = cli.parse_args()
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        print(json.dumps(checks(cfg.weights), indent=2, allow_nan=False))

