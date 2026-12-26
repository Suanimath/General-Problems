"""CPU NumPy one-step reference for the two pinned staggered velocity models.

No JAX, Gin, native solver, training code or unpickler.  Spatial order [x, y].
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
N, DH, DT = 64, np.pi / 32, np.pi / 448
KEYS = ("lc", "epd")
CASES = ("zero", "stream", "steps", "compressible")
MAC = {"lc": 764_411_904, "epd": 2_240_806_912}


def synthetic():
    """Deterministic FP32 faces [4,2,64,64], shared by all implementations."""
    x, y = np.indices((N, N)) * DH
    faces = np.zeros((len(CASES), 2, N, N), dtype=np.float64)
    # psi = sum a*sin(k*x + l*y + phase). Integrate each derivative
    # analytically over its own face. All modes satisfy max(|k|,|l|) < 32.
    for k, l, a, phase in ((0, 4, .21, -.52), (3, 0, .26, .14),
                            (-5, 3, .08, .61), (11, -9, .018, -.78),
                            (31, 20, .004, .11), (-30, 31, .005, .25)):
        arg = k * x + l * y + phase
        faces[1, 0] += a * l * np.sinc(l/N) * np.cos(arg + DH * (k + l/2))
        faces[1, 1] -= a * k * np.sinc(k/N) * np.cos(arg + DH * (k/2 + l))
    # Plateaus and discontinuities with exact zero slopes in both directions.
    index = np.arange(N) // 8
    faces[2, 0] = np.array([.75, -.5, 0, 0, .5, .5, -.75, 1.])[index][None]
    faces[2, 1] = np.array([0, .25, .75, -1., -.25, 0, -.5, -.5])[index][:, None]
    # Use a non-solenoidal input as well. Projection and post-correction order
    # can matter on model outputs even if a physical initial state is solenoidal.
    rng = np.random.Generator(np.random.PCG64(2026122712))
    faces[3] = .5 * faces[1] + rng.integers(-32, 33, (2, N, N)) / 64
    return faces.astype("<f4")


def _batch(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim not in (3, 4) or x.shape[-3:] != (2, N, N) or not np.isfinite(x).all():
        raise ValueError("expected finite face velocities [...,2,64,64]")
    return x.reshape(-1, 2, N, N)


def diagnose(x):
    """Arrays per sample, with derivatives in physical units (including 1/dh)."""
    v = _batch(x)
    dx, dy = ((v - np.roll(v, 1, i)) / DH for i in (2, 3))
    div = dx[:, 0] + dy[:, 1]
    div_rms = np.sqrt(np.mean(div**2, axis=(1, 2)))
    grad_rms = np.sqrt(np.sum(np.mean(dx**2 + dy**2, axis=(2, 3)), axis=1))
    ratio = np.divide(div_rms, grad_rms, out=np.zeros_like(div_rms), where=grad_rms > 0)
    return dict(div_rms=div_rms, grad_rms=grad_rms, ratio=ratio,
                mean=v.mean(axis=(2, 3)), mean_speed2=np.sum(v**2, axis=1).mean(axis=(1, 2)))


def forcing(v):
    a = -.1 * v
    a[0] += np.sin(4 * DH * (np.arange(N) + .5))
    return a


def _flux(c, speed, axis):
    # The signed harmonic correction to upwind equals van-Leer-limited
    # Lax-Wendroff, without forming a ratio of adjacent slopes.
    right = np.roll(c, -1, axis)
    delta = right - c
    pos = speed > 0
    prev = np.where(pos, np.roll(delta, 1, axis), np.roll(delta, -1, axis))
    product = prev * delta
    half = np.divide(product, prev + delta, out=np.zeros_like(delta), where=product > 0)
    slope = half * (1 - np.abs(speed) * DT / DH)
    return speed * np.where(pos, c + slope, right - slope)


def transport(v):
    rhs = np.zeros_like(v)
    for c in range(2):
        for d in range(2):
            speed = .5 * (v[d] + np.roll(v[d], -1, c))
            f = _flux(v[c], speed, d)
            rhs[c] -= (f - np.roll(f, 1, d)) / DH
    return rhs


def linear_solve(v):
    # Orthogonal projection in the nullspace of the backward-difference
    # symbol, combined with the resolvent of the five-point Laplacian.
    d = (1 - np.exp(-2j * np.pi * np.fft.fftfreq(N))) / DH
    dx, dy = d[:, None], d[None, :]
    q = abs(dx)**2 + abs(dy)**2
    u = np.fft.fft2(v)
    div = dx * u[0] + dy * u[1]
    multiplier = np.divide(div, q, out=np.zeros_like(div), where=q != 0)
    u[0] -= dx.conj() * multiplier
    u[1] -= dy.conj() * multiplier
    return np.fft.ifft2(u / (1 + .001 * DT * q)).real


def base(v):
    return linear_solve(v + DT * (forcing(v) + transport(v)))


def correlate(x, layer, rate=1):
    """Periodic cross-correlation of one HWC array by a HWIO filter bank."""
    b, w = layer["b"], layer["w"]
    out = np.broadcast_to(b, x.shape[:2] + b.shape).copy()
    for i, j in np.ndindex(w.shape[:2]):
        shift = ((w.shape[0]//2 - i) * rate, (w.shape[1]//2 - j) * rate)
        out += np.roll(x, shift, axis=(0, 1)) @ w[i, j]
    return out


def network(key, x, layers):
    if key == "lc":
        h = .2 * x
        for layer in layers[:6]:
            h = np.maximum(correlate(h, layer), 0)
        return .01 * correlate(h, layers[6])
    if key != "epd":
        raise ValueError(key)
    h = correlate(x, layers[0])
    for start in (1, 4, 7, 10):
        z = np.maximum(correlate(h, layers[start]), 0)
        z = np.maximum(correlate(z, layers[start + 1], 2), 0)
        z = correlate(z, layers[start + 2])
        h = z + h if start != 10 else z
    return correlate(np.maximum(correlate(h, layers[13]), 0), layers[14])


def _layers(key, params):
    if key not in KEYS:
        raise ValueError(key)
    widths = [3] * 7 if key == "lc" else [3] * 13 + [5, 3]
    channels = [2] + [64] * (len(widths) - 1) + [2]
    # Use names, not a library-dependent dictionary or JAX pytree order.
    if key == "lc":
        towers = [("forward_pass/forward_cnn_tower", 7)]
    else:
        process = "step_fn/process/residual_block_tower/forward_cnn_tower"
        towers = [("step_fn/encode/forward_cnn_tower", 1)]
        towers += [(process + suffix, 3) for suffix in ("", "_1", "_2", "_3")]
        towers += [("step_fn/decode/forward_cnn_tower", 2)]
    names = ["modular_step_model/~/" + prefix + "/periodic_conv_2d"
             + (f"_{j}" if j else "") + "/~/conv2_d"
             for prefix, count in towers for j in range(count)]
    if set(names) != set(params):
        raise ValueError("wrong layer names")
    layers = []
    for i, (k, name) in enumerate(zip(widths, names, strict=True)):
        layer = params[name]
        expected = (k, k, channels[i], channels[i+1])
        if (set(layer) != {"b", "w"} or layer["b"].shape != expected[-1:]
                or layer["w"].shape != expected):
            raise ValueError((name, expected))
        layers.append({a: v.astype(np.float64, copy=False) for a, v in layer.items()})
    if N*N * sum(layer["w"].size for layer in layers) != MAC[key]:
        raise ValueError("bad convolution count")
    return layers


def step(key, x, params):
    """Reference step from pinned params, returns FP64 with input shape."""
    layers = _layers(key, params)
    result = []
    for v in _batch(x):
        target = base(v) if key == "lc" else v
        cnn = network(key, np.moveaxis(target, 0, -1), layers)
        change = np.moveaxis(cnn, -1, 0)
        result.append(target + change if key == "lc" else v + DT * (forcing(v) + change))
    return np.stack(result).reshape(np.shape(x))


def pinned(directory, key):
    # Only the pinned numeric reader and its manifest are shared. No JAX.
    for name, digest in (("objects.py", "4ccdb90e8bfb264c4c9284be8a609117356492df59c44aea74f8613ec9b9dc9e"),
                         ("manifest.json", "29494df04a625bcdc77177798fbc4eeeda8971a316310fbd8dece988ef1a19a5"),
                         ("../learned/checkpoint.py", "3e751f2e3911963c2bdf2f419bebae6732270b812e5f5af7fe3552bccff99991")):
        if hashlib.sha256((HERE.parent / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"reader changed since 4311209: {name}")
    if str(HERE.parents[1]) not in sys.path:
        sys.path.insert(0, str(HERE.parents[1]))
    from companions.objects import checked
    return checked(directory, key)


def summary(x):
    return {name: values.tolist() for name, values in diagnose(x).items()}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--weights", required=True, type=Path)
    cli.add_argument("--pairs", type=Path, help="new file, numeric arrays only")
    args = cli.parse_args()
    faces = synthetic()
    pairs = {"faces": faces}
    for key in KEYS:
        pairs[key] = step(key, faces, pinned(args.weights, key))
    if args.pairs:
        with args.pairs.open("xb") as f:
            np.savez(f, **pairs)
    print(json.dumps({k: summary(v) for k, v in pairs.items()}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

