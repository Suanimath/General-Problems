"""Check the sufficient statistics and recompute fits, validation diagnostics and charges."""
import math

from registry import FIT, GROUPS, PINS, SUBSETS, check, digest, hash_text, load, np, rows


def geometry(k):
    i, j = np.indices((k+1, k+1))
    inv = 1./np.maximum(i*i+j*j, 1)
    inv[0, 0] = 0.
    return inv, i*i*inv, (i > 0) & (j <= i)


def valid(a, k, subset):
    iq, _, keep = geometry(k)
    t = np.arange(k+1)
    keep[k] &= {"odd": t % 2 == 1, "upper": (t >= k//2) & (t < k), "bare": False}[subset]
    check(a.shape == (2, 9, k+1, k+1) and a.dtype == np.float64 and np.isfinite(a).all(),
          "invalid calibration array")
    check(not a[:, :, ~keep].any() and not a[:, [1, 8]].any() and (a[:, [0, 4, 5]] >= 0).all()
          and np.allclose(a[:, 3], a[:, 2]*iq, rtol=1.e-14, atol=0.), ("moment support", subset))
    for half in a:
        check(max(abs(half[7].sum()), abs((half[7]*iq).sum())) <= 1.e-10, "conservation of bracket")


def divide(x, y, mask):
    return np.divide(x, y, where=mask, out=np.zeros_like(y))


def solve(a, joint):
    # Regress each normal using the 2x2 Gram system, then center the direction.
    w, _, z, _, _, j, t, c, _ = a.sum(-1)
    det = w*j-c*c
    b = np.clip(divide(w*t+c*z, det, det > 1.e-11*w*j), -.5, 0) if joint else np.zeros_like(w)
    d = np.maximum(divide(z+b*c, w, w > 0.), -.05)
    if not joint:
        return 1+b, d, b, b, np.zeros_like(b, dtype=bool)
    _, angle, tri = geometry(len(w)-1)
    center = divide((angle*a[0]).sum(-1), w, w > 0.)
    h = (angle-center[:, None])*tri
    den = (a[0]*h*h).sum(-1)
    gain = 1+b
    beta = divide((h*(a[2]+(gain-1)[:, None]*a[7])).sum(-1), den, den > 1.e-12*w)
    reduction = -(beta[:, None]*h).min(-1)
    limited = reduction > d+.05
    beta[limited] *= (d[limited]+.05)/reduction[limited]
    return gain, d, center, beta, limited


def evaluate(a, fit, angular):
    g, r, c, m, limit = fit
    inv, angle, tri = geometry(len(g)-1)
    b, d = (g-1)[:, None], r[:, None]
    if angular:
        d = d+m[:, None]*(angle-c[:, None])*tri
    w, _, z, _, loss, j, t, cross, _ = a
    error = (loss+b*b*j+d*d*w-2*(b*t+d*z+d*b*cross)).sum()
    diff = d*w-b*cross-z
    truth = z-cross
    return dict(error2=error, fraction=1-error/loss.sum(), Z_bias=diff.sum()/truth.sum(),
                E_bias=(diff*inv).sum()/(truth*inv).sum(), max_layer_Z=abs(diff.sum(-1)).max(),
                max_layer_E=abs((diff*inv).sum(-1)).max(), minimum=d.min(),
                changed=int(limit.sum()) if angular else 0)


def compare(record, **values):
    check(record.keys() == values.keys(), "calibration schema")
    for k, x in values.items():
        ok = (math.isclose(float(record[k]), x, rel_tol=1.e-10, abs_tol=1.e-13)
              if isinstance(x, (float, np.floating)) else str(x) == record[k])
        check(ok, ("calibration", k, x, record[k]))


def costs(cost, src, n, length, fine):
    batch = int(cost["batch"])
    f = lambda k: (k/(1.5*n))**2*math.log(k)/math.log(1.5*n)
    fft = length*(f(fine)+5*f(1.5*fine)+12)
    times = [float(cost[x]) for x in ("read_s", "setup_s", "fit_s", "device_s")]
    check(cost["src"] == src and int(cost["n"]) == n and int(cost["states"]) == length
          and hash_text(cost["source"]) and 0 < batch < length//2 and length % (2*batch) == 0
          and all(0 < x < math.inf for x in times)
          and math.isclose(sum(times[:3]), float(cost["total_s"]), rel_tol=1.e-12)
          and math.isclose(fft, float(cost["units"]), rel_tol=1.e-12), ("fit cost", src))
    return batch


def control_charge(legacy, src, n, length, fine):
    # Earlier transport estimator shares a high-resolution bracket and warms
    # three separate five-stage steppers, including a 25n/16 padded one.
    [v] = [r for r in legacy if r["src"] == src and int(r["n"]) == n]
    batch = int(v["batch"])
    price = lambda m: (m/(1.5*n))**2*math.log(m)/math.log(1.5*n)
    large = price(25*n//16)
    training = length*(price(fine)+5*price(1.5*fine)+14+9*large)
    startup = batch*(54+29*large)
    check(int(v["samples"]) == length and batch > 0 and length % batch == 0
          and all(math.isclose(float(v[k]), x, rel_tol=1.e-12) for k, x in
                  (("training_fft", training), ("warmup_fft", startup), ("units", training+startup))),
          ("prior calibration cost", src))


def replay(folder, prior):
    meta = load(folder/"provenance.json")
    check(meta["code"] == {k: PINS["halo/"+k] for k in ("identify.py", "lattice.py")}
          and meta["shared"] == {k: PINS["transport/"+k] for k in
                                 ("angular.py", "device_fit.py", "profile_fit.py")}
          and meta["files"] == {k: digest(folder/k) for k in FIT}, "calibration provenance")
    charges = rows(folder/"calibration.csv")
    legacy = rows(prior/"calibration_cost.csv")
    tests = rows(folder/"validation.csv")
    layers, checks = iter(rows(folder/"layers.csv")), iter(rows(folder/"check.csv"))
    refs = rows(prior/"layers.csv")+rows(prior/"angular.csv")
    distances = []
    examples = []
    with np.load(folder/"moments.npz", allow_pickle=False) as saved:
        check(sorted(saved.files) == sorted(src+"_"+s for src, *_ in GROUPS for s in SUBSETS),
              "half records")
        for cost, (src, n, length, fine) in zip(charges, GROUPS, strict=True):
            batch = costs(cost, src, n, length, fine)
            control_charge(legacy, src, n, length, fine)
            examples.extend((src, n, i, key) for i in (0, length//2, length-batch) for key in SUBSETS)
            k = n//2
            bare = saved[src+"_bare"]
            for key in SUBSETS:
                pair = saved[src+"_"+key]
                valid(pair, k, key)
                check(np.array_equal(pair[:, 0, :k], bare[:, 0, :k]), "different training energy")
                avg = pair.mean(0)
                for method in ("joint", "flux"):
                    joint = method == "joint"
                    spec = dict(source=src, n=n, subset=key, method=method)
                    for name, learn, test in (("early", pair[0], pair[1]), ("late", pair[1], pair[0]),
                                               ("all", avg, avg)):
                        params = solve(learn, joint)
                        for angular in range(1+joint):
                            compare(next(checks), **spec, fit=name, angular=bool(angular),
                                    **evaluate(test, params, angular))
                    for i, (g, d, u, m, limited) in enumerate(zip(*params, strict=True)):
                        compare(next(layers), **spec, normal=i, gain=g, extra=d, center=u, slope=m,
                                limited=limited)
                    if key == "bare":
                        for field, x in zip(("gain", "extra", "center", "slope") if joint
                                            else ("gain", "extra"), params):
                            target = [r for r in refs if r["source"] == src and int(r["n"]) == n
                                      and r["method"] == method and ("center" in r) == (field in
                                      ("center", "slope"))]
                            check([int(r["normal"]) for r in target] == list(range(k)), "old layers")
                            distances.append(float(max(abs(x[:-1]-[float(r[field]) for r in target]))))
    check(next(layers, None) is next(checks, None) is None and len(distances) == 12
          and max(distances) <= 1.e-9, "extra rows or prior calibration changed")
    for v, sample in zip(tests, examples, strict=True):
        check((v["src"], int(v["n"]), int(v["index"]), v["subset"]) == sample
              and all(0 <= float(v[k]) <= 1.e-11 for k in ("field", "moments")), "fit gate")
    return dict(layers=588, half_checks=54, examples=len(examples), prior_max_abs=max(distances),
                source_arrays={v["src"]: v["source"] for v in charges}), meta["hardware"]
