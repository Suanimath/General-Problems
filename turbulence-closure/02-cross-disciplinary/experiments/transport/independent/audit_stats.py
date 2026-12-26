"""Independent reductions of the published compact archive, no solver imports."""
from functools import lru_cache
from math import comb
import numpy as np

from audit_ledger import check

METRICS = ("log_E", "d_E", "d_Z", "omega1", "energy_abs", "enstrophy_abs",
           "energy_drift_abs", "enstrophy_drift_abs")
BUDGET = ("fft_units", "device_s", "wall_s")
REPS = 50000


def valid_archive(p, name, good, c):
    k = round(c.n / np.sqrt(2))+1
    arrays = []
    for suffix, shape in (("spectrum", (c.count, 3, 2, k)), ("moments", (c.count, 3, 6)),
                          ("first", (c.count, 3)), ("history", (c.horizon+1, 6))):
        a = p[name+"_"+suffix]
        check(a.shape == shape and a.dtype == np.float64, (name, suffix, "shape"))
        if suffix != "history":
            check(np.isfinite(a[good]).all() and np.isnan(a[~good]).all(),
                  (name, suffix, "missingness"))
        arrays.append(a)
    power, moment, one, history = arrays
    if not good.any():
        check(np.isnan(history).all(), "undefined ensemble")
        return arrays[:3]
    check(np.isfinite(history).all() and (power[good] >= 0).all()
          and not power[good, :, :, 0].any(), (name, "spectral health"))
    close = lambda a, b: np.allclose(a, b, rtol=4.e-11, atol=2.e-13)
    for a in (power, moment):
        check(close(a[good, 0], (a[good, 1]+a[good, 2])/2.), (name, "halves"))
    check(close(power[good].sum(axis=-1), moment[good, :, :2]), (name, "E/Z totals"))
    mid = (c.burn+c.horizon)//2
    for j, (left, right) in enumerate(((c.burn, c.horizon), (c.burn, mid), (mid, c.horizon))):
        x = history[left:right+1]
        avg = ((x[:-1]+x[1:])/2).mean(axis=0)
        check(close(avg, moment[good, j].mean(axis=0)), (name, left, right, "history mean or burn"))
    return arrays[:3]


def score(path, case, failed):
    result = {}
    with np.load(path, allow_pickle=False) as p:
        available = p["available"]
        check(available.shape == (case.count,) and available.dtype == np.bool_
              and (case.src == "case1" or available.all()), "reference availability")
        target, truth, _ = valid_archive(p, "public", available, case)
        for name, bad in failed.items():
            keep = available & ~bad
            power, moment, short = valid_archive(p, name, keep, case)
            observed = target[..., 1:case.n//2+1]
            forecast = power[..., 1:case.n//2+1]
            with np.errstate(invalid="ignore", divide="ignore"):
                logdiff = (np.log(observed[:, :, 0].clip(min=1.e-30))
                           - np.log(forecast[:, :, 0].clip(min=1.e-30)))
                rms = np.sqrt((logdiff**2).mean(axis=-1))
                deltas = (observed[:, 0]-forecast[:, 0])**2
                relative = np.sqrt(deltas.sum(axis=-1)/(observed[:, 0]**2).sum(axis=-1))
                averages = np.abs(moment[:, 0, :2]/truth[:, 0, :2]-1.)
                drift = np.abs((moment[:, 2]-moment[:, 1])-(truth[:, 2]-truth[:, 1]))/truth[:, 0]
            r = dict(log_E=rms[:, 0], d_E=relative[:, 0], d_Z=relative[:, 1],
                     omega1=short[:, 0], energy_abs=averages[:, 0],
                     enstrophy_abs=averages[:, 1], energy_drift_abs=drift[:, 0],
                     enstrophy_drift_abs=drift[:, 1], early_log_E=rms[:, 1], late_log_E=rms[:, 2])
            check(all(np.isfinite(v[keep]).all() and np.isnan(v[~keep]).all()
                      for v in r.values()), (name, "invalid conditional scores"))
            result[name] = r
    return result, available


@lru_cache(5)
def samples(n, width):
    # Draw indices directly. Do not reuse the production multiplicity matrices.
    rng = np.random.default_rng(251226)
    starts = rng.integers(0, n, size=(REPS, (n+width-1)//width))
    sampled = starts[:, :, None]+np.arange(width)
    return (sampled.reshape(REPS, -1)[:, :n] % n).astype(np.int16)


def intervals(delta, keep, block):
    """For KF, bootstrap the observed pairs. For Case 1, retain original positions."""
    if not keep.any():
        return (None,)*4
    if block:
        indices = samples(len(delta), block)
        counts = keep[indices].sum(axis=1)
        total = np.where(keep, delta, 0.)[indices].sum(axis=1)
        values = total[counts>0]/counts[counts>0]
    else:
        x = delta[keep]
        values = x[samples(len(x), 1)].mean(axis=1)
    return tuple(map(float, np.quantile(values, [.025, .975, .0125, .9875])))


def exact(first, second):
    """Doubled smaller binomial tail for paired binary discordances."""
    n = first+second
    tail = sum(comb(n, j) for j in range(min(first, second)+1))
    return min(1., 2*tail/(2**n))


def paired(a, b, common, width):
    delta = b-a
    low, high, lower, upper = intervals(delta, common, width)
    mean = lambda v: float(v[common].mean()) if common.any() else None
    ga, reference = mean(delta), mean(b)
    return dict(common=int(common.sum()), candidate=mean(a), reference=reference,
                gained=ga, reduction_pct=100*ga/reference if reference else None,
                better=int((delta[common]>0).sum()) if common.any() else None,
                worse=int((delta[common]<0).sum()) if common.any() else None,
                low95=low, high95=high, low975=lower, high975=upper)


def contrasts(case, main, scores, failed, resources, available):
    comparisons = {}
    width = 4 if case.src == "case1" else 0
    for b in scores:
        if main == b:
            continue
        f, g = failed[main], failed[b]
        keep = available & ~f & ~g
        x, y = scores[main]["log_E"], scores[b]["log_E"]
        diff = paired(x, y, keep, width)
        rescue, harm = int((g&~f).sum()), int((f&~g).sum())
        p = exact(rescue, harm)
        lo, hi, flo, fhi = intervals(g.astype(float)-f, np.ones(case.count, bool), width)
        ratio = {k+"_ratio": resources[main][k]/resources[b][k]
                 for k in (*BUDGET, "full_charge", "job_s")}
        within = all(resources[main][k] <= resources[b][k] for k in BUDGET)
        registered = case.name == "extended" and b in ("ngm6", "jh")
        joint = bool(registered and within and not f.any() and rescue
                     and p < .025 and keep.any() and diff["low975"] > 0.)
        rec = dict(**diff, **ratio, registered=registered, all_paired=bool(keep.all()),
                   candidate_failed=int(f.sum()), base_failed=int(g.sum()),
                   rescued=rescue, new_failures=harm, exact_two_sided=p,
                   failure_gain=(rescue-harm)/case.count, failure_low=lo, failure_high=hi,
                   fewer_low975=flo, fewer_high975=fhi, within=within,
                   conservative=within and ratio["full_charge_ratio"] <= 1.,
                   within_with_setup=within and ratio["job_s_ratio"] <= 1., meets_joint=joint)
        if width:
            fresh = keep & ~np.isin(case.ids, [0, 9, 19])
            rec["added"] = paired(x, y, fresh, width)
        comparisons[b] = rec
    return comparisons


def summary(case, scores, failed, cost, available):
    methods = {}
    for name, data in scores.items():
        f = failed[name]
        mask = available & ~f
        avg = lambda v: float(v[mask].mean()) if mask.any() else None
        measures = {m: avg(data[m]) for m in METRICS}
        methods[name] = dict(**measures, **cost[name], successful=int((~f).sum()),
                             scored=int(mask.sum()))
    candidates = [m for m in methods if not failed[m].any() and methods[m]["scored"]]
    for m, v in methods.items():
        eligible = [k for k in candidates if all(cost[k][t] <= cost[m][t] for t in BUDGET)]
        rank = lambda k: (methods[k]["log_E"], *(cost[k][t] for t in BUDGET), k)
        best = min(eligible, key=rank, default=None)
        dominated = any(m not in candidates or (methods[k]["log_E"] <= v["log_E"]
                        and any(methods[k][t] < v[t] for t in (*BUDGET, "log_E")))
                        for k in eligible if k != m)
        v.update(frontier=m in candidates and not dominated, best_within=best)
    return methods

