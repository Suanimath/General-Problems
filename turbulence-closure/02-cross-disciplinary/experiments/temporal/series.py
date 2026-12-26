"""Whole-trajectory temporal diagnostics, NumPy only. Arrays [member,time,channel]."""
from functools import lru_cache
import numpy as np

FIELDS = ("E", "Z", "E_1_4", "E_17_32")
LOSSES = ("centered_w1", "structure", "spread", "drift")
LAGS = (2, 8, 32, 64)
DRAWS, SEED = 10_000, 251226


def features(x, stride=1):
    x = np.asarray(x, dtype=np.float64)
    if (x.ndim != 3 or x.shape[-1] != 4 or stride not in (1, 2)
            or stride*(x.shape[1]-1) < max(LAGS) or not np.isfinite(x).all()):
        raise ValueError("incorrect member/time axis or non-finite complete trajectory")
    centered = x-x.mean(axis=1, keepdims=True)
    centered = np.where(np.ptp(x, axis=1, keepdims=True) == 0., 0., centered)
    var = (centered**2).mean(axis=1)
    increments = []
    for lag in LAGS:
        d = lag//stride
        power = ((x[:, d:]-x[:, :-d])**2).mean(axis=1)
        increments.append(np.divide(power, 2*var, out=np.zeros_like(var), where=var > 0))
    # Integrate the linear interpolant. An odd number of intervals has a
    # midpoint halfway between samples. Subdivide only that interval.
    n = x.shape[1]-1
    k = n//2
    intervals = .5*(x[:, :-1]+x[:, 1:])
    change = intervals[:, -k:].sum(axis=1)-intervals[:, :k].sum(axis=1)
    if n % 2:
        change += (x[:, k+1]-x[:, k])/4
    return dict(centered=np.sort(centered, axis=1), sd=np.sqrt(var),
                drift=change/(n/2), V=np.stack(increments, axis=1))


def errors(x, y):
    sd = y["sd"]
    if (sd <= 0).any():
        raise ValueError("reference has no fluctuations")
    result = np.stack((
        np.abs(x["centered"] - y["centered"]).mean(axis=1)/sd,
        np.abs(x["V"] - y["V"]).mean(axis=1),
        np.abs(x["sd"]/sd - 1.),
        np.abs(x["drift"] - y["drift"])/sd,
    ), axis=1)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite temporal loss")
    return result


def with_macro(a):
    return np.concatenate((a, a.mean(axis=-1, keepdims=True)), axis=-1)


@lru_cache(maxsize=4)
def weights(n):
    rng = np.random.Generator(np.random.PCG64(SEED))
    counts = rng.multinomial(n, np.full(n, 1/n), size=DRAWS)
    return counts/n


def interval(d):
    """Paired differences d[member,loss,channel]. No time-axis bootstrap."""
    if len(d) < 2:
        return np.full((2,)+d.shape[1:], np.nan)
    draws = weights(len(d)) @ d.reshape(len(d), -1)
    return np.quantile(draws, (.025, .975), axis=0).reshape((2,)+d.shape[1:])


def noise(y):
    # All N*(N-1) ordered pairs, preserving the reference denominator.
    a = np.concatenate([errors({k: np.roll(u, i, axis=0) for k, u in y.items()}, y)
                        for i in range(1, len(y["sd"]))])
    a = with_macro(a)
    return np.stack((a.mean(axis=0), *np.quantile(a, (.25, .5, .75), axis=0)))


def value(v):
    return float(v) if np.isfinite(v) else None


def rows(grid, tags, primary, result, ok):
    """Observed losses [method,member,loss,field], plus unpooled diagnostics."""
    raw = with_macro(result["loss"])
    ix = tags.index(primary)
    means, pairs, finite_window = [], [], []
    for m, tag in enumerate(tags):
        good = ok[m]
        for j, field in enumerate((*FIELDS, "macro")):
            row = dict(grid=grid, tag=tag, field=field, completed=int(good.sum()),
                       failed=int((~good).sum()))
            for r, metric in enumerate(LOSSES):
                row[metric] = value(raw[m, good, r, j].mean()) if good.any() else None
            detail = {}
            if j < len(FIELDS) and good.any():
                spread = result["sd"][m, good, j]
                detail.update(mean_sd=spread.mean(), constants=int((spread == 0).sum()),
                              mean_change=result["drift"][m, good, j].mean())
                detail.update({f"V{lag}": result["V"][m, good, k, j].mean()
                               for k, lag in enumerate(LAGS)})
            means.append({**row, **detail})
        if tag in (primary, "public"):
            continue
        both = ok[ix] & good
        gain = raw[m, both]-raw[ix, both]
        l, h = interval(gain)
        for j, field in enumerate((*FIELDS, "macro")):
            row = dict(grid=grid, tag=primary, base=tag, field=field,
                       common=int(both.sum()), candidate_failed=int((~ok[ix]).sum()),
                       base_failed=int((~good).sum()))
            for r, metric in enumerate(LOSSES):
                for key, a in (("candidate", raw[ix, both]), ("base", raw[m, both]),
                               ("gain", gain)):
                    row[metric+"_"+key] = value(a[:, r, j].mean()) if len(gain) else None
                row[metric+"_low95"] = value(l[r, j])
                row[metric+"_high95"] = value(h[r, j])
            pairs.append(row)
    for j, field in enumerate((*FIELDS, "macro")):
        for r, metric in enumerate(LOSSES):
            finite_window.append(dict(grid=grid, field=field, metric=metric,
                tracks=int(ok.shape[1]), **dict(zip(("mean", "q25", "median", "q75"),
                                                    result["noise"][:, r, j]))))
    return means, pairs, finite_window
