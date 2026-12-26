"""Check the development inputs, calibration receipts, numerical gate and frozen choice."""
import hashlib
import math

from clocking import (EXP, ROOT, PINS, prev, check, np, digest, rows, load, hash_text, old,
                      count, reserve_fields)
from design import GROUPS, RNG, FALLBACK, LIMIT, pool, model, trials, select, roster

canonical = prev.canonical
VISIBLE = "cascade/development/visible.npz"
VISIBLE_BLOB = "7e3dd4d5e0b5ebbd960bfecf92b0adfd6689e18d"  # git blob at 058aa73
PREFIX = "a211204a6853ef05f57538dfa098f12afafec68ddb323688832216e35edef4d3"
SOURCES = (("kf", 64, 490, 256), ("case1", 128, 100, 1024))
HISTORY = ("kf256/data/short_tracks.csv", "sweep/results/pressure/run.json")
FIT = ("cost.csv", "coarse.csv", "validation.csv", "moments.npz")


def evidence(spec):
    for name in (prev.START, prev.PREV):
        check(digest(EXP/name) == PINS[name], "changed earlier plan")
    blob = (EXP/VISIBLE).read_bytes()
    check(hashlib.sha1(f"blob {len(blob)}\0".encode()+blob).hexdigest() == VISIBLE_BLOB,
          "visible summaries differ from the registered CPU artifact")
    common = {"transport/"+k for k in ("executor.py", "propagate.py", "contract.py", "law.py",
              "lowcost.cu", "profile_fit.py", "device_fit.py", "folded.cu")}
    dev = {k: v for k, v in PINS.items() if k.startswith(("deviator/", "reserve/"))
           or k in common or k == "halo/calibrate_memory.py" or (k.startswith("cascade/")
           and k.count("/") == 1 and k[8:] not in ("REGISTER.md", "roster_tail.py", "run_tail.py"))}
    dev[VISIBLE] = hashlib.sha256(blob).hexdigest()
    for folder, files in (("cascade/fit", (*FIT, "calibration.json")),
                          ("cascade/validation", ("verified.json", "checks.csv")),
                          ("reserve/tuning", (*prev.TUNING[:-1], "choice.json")),
                          ("transport/fit", ("layers.csv", "splitting.csv", "calibration_cost.csv")),
                          ("transport/ring_fit", ("layers.csv",))):
        dev.update({folder+"/"+k: digest(EXP/folder/k) for k in files})
    extra = {k: digest(EXP/k) for k in HISTORY}
    extra.update({"cascade/tuning/"+f: digest(ROOT/"tuning"/f) for f in (*prev.TUNING, "choice.json")})
    for name, h in (PINS | dev | extra).items():
        key = name.removeprefix("transport/") if name.startswith("transport/") else "../"+name
        check(spec["code"].get(key) == h, ("missing deployed source", key))
    return dev


def training(folder, expected=PREFIX, side=256):
    """Recreate the KF raw FP64 input identity, probe and eight projected development windows."""
    grid = reserve_fields.Physical(64)
    raw = hashlib.sha256((folder/"validation.header").read_bytes())
    fit = hashlib.sha256()
    fields = []
    for i in range(0, 500, 4):
        block = (folder/f"frames-{i:03d}.raw").read_bytes()
        raw.update(block)
        for frame in np.frombuffer(block, dtype="<f4").reshape(4, side, side):
            if not fields:
                first = old.reserve.array_id(frame)
            if len(fields) >= 10:
                fit.update(np.ascontiguousarray(frame.T, dtype="<f8"))
            fields.append(grid.fingerprint_input(frame))
    check(raw.hexdigest() == expected, "wrong validation trajectory")
    fields = np.stack(fields)
    windows = hashlib.sha256()
    for t in range(145):
        windows.update(fields[np.asarray(prev.ORIGINS)+t])
    return dict(raw=fit.hexdigest(), windows=windows.hexdigest(), probe=old.reserve.array_id(fields[250]),
                first=dict(trajectory=0, raw=first, input=old.reserve.array_id(fields[0])))


def templates(jobs):
    unique = {}
    for j in jobs.values():
        for p in (j["main"], j["early"]):
            unique[canonical(p)] = p
    for k in (64, 80, 112, 160, 320):
        p = model("ladder", k, .088 if k == 320 else .145)
        for q in (p, dict(p, profile="outward"), dict(p, guard=False)):
            unique[canonical(q)] = q
    return list(unique.values())


def gate(jobs, tests, log, probe):
    plans = templates(jobs)
    check(canonical(plans) == canonical(log["settings"]) and len(plans) == 172
          and len(tests) == log["count"] == 348, "gate size or model list")
    cases = [(src, n, i, p, r) for src, n, *_ in SOURCES
             for i, p in enumerate(plans if src == "kf" else [model("ladder", 112, .145)]*2)
             for r in (0, 1)]
    inputs = {("kf", 1): probe}
    for row, (src, n, i, p, r) in zip(tests, cases, strict=True):
        expected = inputs.setdefault((src, r), row["input"])
        check(hash_text(expected) and row["input"] == expected and 0 <= int(row["guards"]) <= 12
              and 0 <= float(row["relative"]) < 1.e-10
              and all(row[key] == str(x) for key, x in dict(src=src, n=n, model=i, probe=r,
                  method=p["method"], k=p["k"]).items()), ("gate", src, i, r))
    check(len(set(inputs.values())) == 4, "gate input identities")
    for grp, rec in zip(GROUPS, log["notes"], strict=True):
        check(rec["group"] == grp and rec["tag"] == FALLBACK[grp], "restart target")
        for t, v in zip((6, 7), rec["restarts"], strict=True):
            check(v["start"] == t and v["steps"] == count(jobs[rec["tag"]], t+1)
                  and hash_text(v["images"]) and hash_text(v["monitor"]), ("restart", grp, t))
    return max(float(r["relative"]) for r in tests)


def profile(power, action, layers, cost, k):
    """Check the coarse moments, diffusivity and two balance identities. No tail solver here."""
    check(power.shape == (k, k) and action.shape == (k,) and np.isfinite(action).all()
          and np.isfinite(power).all() and abs(action.sum()) <= 1.e-9 and np.all(power >= 0.)
          and not (np.triu(power, 1).any() or power[0].any()), "invalid visible support")
    i, b = np.indices(power.shape)
    j = np.arange(1, k-1)
    cut = (j+.5)/k
    psi = np.sin(3.2*np.pi*(cut-.5))**2*((cut > .5) & (cut < 13/16))
    u = power.sum(1)[1:]/np.arange(1, k)
    D = (psi @ (-action.cumsum()[j]))/(psi @ (-np.diff(u)*2*(j*(j+1.))**2/(2*j+1)))
    fast = power*(i >= 3*k//4)
    c = 1+(fast*(b/np.maximum(1, i))**2).sum()/fast.sum()
    check(0 < D < math.inf and 1 <= c <= 2 and math.isclose(D, float(cost["D"]), rel_tol=1.e-10)
          and math.isclose(c, float(cost["c"]), rel_tol=1.e-11), "visible parameters")
    d, p = [np.array([float(r[q]) for r in layers]) for q in ("outward", "paired")]
    theta, mul, ret = (float(cost[q]) for q in ("theta", "multiplier", "return_rate"))
    expected = mul*d-ret*((np.arange(k) > 0) & (np.arange(k) <= k//2))
    check(0. < theta <= 1/(c*k*k) and 0 <= ret <= .05 and d.min() >= 0 and not d[:3*k//4].any()
          and p.min() >= -.05 and np.allclose(p, expected, rtol=1.e-11, atol=1.e-14),
          "paired injection")
    z = (power*d[:, None]).sum()
    e = (power*p[:, None]/np.maximum(1, i*i+b*b)).sum()
    check(0 < z < math.inf and math.isclose(z, (power*p[:, None]).sum(), rel_tol=1.e-10)
          and math.isclose(e, theta*z, rel_tol=1.e-10), "joint enstrophy/energy balance")


def calibration(folder, visible, dev, raw_hash):
    meta = load(folder/"calibration.json")
    check(meta["own"] == {k: dev["cascade/"+k] for k in
          ("config.py", "line_model.py", "observe.py", "development/visible.npz")}
          and meta["kernels"] == {k: dev["transport/"+k] for k in ("law.py", "device_fit.py")}
          and meta["data"] == {k: dev["cascade/fit/"+k] for k in FIT}, "fit provenance")
    checks, profiles = rows(folder/"validation.csv"), rows(folder/"coarse.csv")
    costs = rows(folder/"cost.csv")
    summary = {}
    check(len(profiles) == 96 and len(checks) == 22 and costs[0]["input"] == raw_hash,
          "raw KF calibration identity or row counts")
    with np.load(visible, allow_pickle=False) as ref, np.load(folder/"moments.npz", allow_pickle=False) as z:
        check(sorted(z.files) == ["case1_action", "case1_power", "kf_action", "kf_power"], "fit moments")
        for r, (src, n, length, side) in zip(costs, SOURCES, strict=True):
            batch = int(r["batch"])
            units = length*(4+(side/(1.5*n))**2*math.log(side)/math.log(1.5*n))
            check((r["src"], int(r["n"]), int(r["count"])) == (src, n, length)
                  and 0 < batch and length % batch == 0 and hash_text(r["input"]) and hash_text(r["coarse"])
                  and all(0 < float(r[k]) < math.inf for k in ("read_s", "fit_s", "device_s"))
                  and math.isclose(float(r["read_s"])+float(r["fit_s"]), float(r["total_s"]), rel_tol=1.e-13)
                  and math.isclose(units, float(r["units"]), rel_tol=1.e-13), ("calibration cost", src))
            keys = ["power", "resolved_action", "interior_D", "outward", "paired"]
            keys += [f"{x}_{t}" for t in (0, length//(2*batch)*batch, length-batch) for x in ("visible", "stress")]
            part = [v for v in checks if v["src"] == src and int(v["n"]) == n]
            check([v["field"] for v in part] == keys and all(0 <= float(v["relative"]) <= 1.e-10
                  for v in part), ("projection gate", src))
            layers = [v for v in profiles if v["src"] == src and int(v["n"]) == n]
            check([int(v["j"]) for v in layers] == list(range(n//2)), "coarse layer indices")
            diffs = {}
            for name in ("action", "power"):
                x = ref[f"{src}_{n}_{name}"].mean(0)
                delta = float(np.linalg.norm(z[src+"_"+name]-x)/np.linalg.norm(x))
                check(delta <= 1.e-10, ("registered visible moments", src, name))
                diffs[name] = delta
            profile(z[src+"_power"], z[src+"_action"], layers, r, n//2)
            summary[src] = dict(raw=r["input"], coarse=r["coarse"], differences=diffs,
                                units=units, total_s=float(r["total_s"]))
    return summary, meta["hardware"]


def registration(spec, cfg, train):
    dev = evidence(spec)
    cal, hw = calibration(ROOT/"fit", EXP/VISIBLE, dev, train["raw"])
    v, t = ROOT/"validation", ROOT/"tuning"
    log = load(v/"verified.json")
    check(log["checks"] == dev["cascade/validation/checks.csv"] and log["code"] ==
          {k: dev["cascade/"+k] for k in ("config.py", "validate_tail.py", "observe.py",
          "line_model.py", "fit/calibration.json", "SCREEN.md", "DERIVATION.md")}, "gate sources")
    jobs = pool()
    limit = gate(jobs, rows(v/"checks.csv"), log, train["probe"])
    plan = load(t/"plan.json")
    hwlist = [hw, plan["hardware"], log["hardware"], spec["hardware"]]
    check(all(m["precision"] == "float64/complex128" and m["shared"] is True
              and m["device"] == hwlist[-1]["device"] for m in hwlist), "device or precision")
    check(load(EXP/"reserve/tuning/plan.json")["input"] == train["windows"], "prior developer input")
    expected = dict(entrants=list(jobs.values()), seed=RNG, origins=list(prev.ORIGINS), horizon=144,
                    burn=40, sources=dev, fields=train["windows"], hardware=plan["hardware"])
    check(canonical(plan) == canonical(expected), "wrong development plan")
    batches, windows = rows(t/"batches.csv"), rows(t/"windows.csv")
    trial = trials(jobs, batches, windows)
    prev.common.compare_selection(trial, rows(t/"selection.csv"))
    selected = select(trial)
    budget = {k: sum(float(v[k]) for v in batches) for k in prev.BUDGET}
    choice = dict(selected=selected, costs=budget, files={k: digest(t/k) for k in prev.TUNING})
    check(canonical(load(t/"choice.json")) == canonical(choice), "development choice")
    h = digest(t/"choice.json")
    legacy, original = [{j["tag"]: j for j in load(EXP/path)["jobs"]} for path in (prev.PREV, prev.START)]
    required = roster(legacy, original, jobs, selected, h)
    check(canonical(cfg) == canonical(required) == canonical(spec["config"]), "deployment configuration")
    compile_s = load(t/"compile.json")["shared_s"]
    check(all(0 <= v < math.inf for v in (compile_s, spec["prepare_s"], spec["compile_s"])), "setup time")
    return dict(registry=PINS[prev.PREV], input_plan=PINS[prev.START], choice=h, selected=selected,
                calibration=cal, gate_rows=348, max_probe_error=limit, dev_input=train["windows"],
                tuned=124, tuning_budget=budget, windows=len(windows), tuning_shared_compile_s=compile_s,
                over_li=[r["tag"] for r in trial if not r["within"]], li_limit=LIMIT,
                hardware=spec["hardware"], same_metadata=all(m == hwlist[0] for m in hwlist))

