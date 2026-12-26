"""Independent integer-grid reconstruction, leave-one-window-out selection, and formal roster."""
from dataclasses import asdict
import math
from clocking import CASE, PINS, prev, common, check, charge, count, hash_text, np

RNG = 2026122701
GROUPS = ("ladder", "jh", "ngm6", "line")
NAMES = ("ladder", "low_jh", "low_ngm6", "low_line")
FALLBACK = dict(zip(GROUPS, ("ladder_80_145_100", "jh_80_145_163",
                             "ngm6_32_145_100", "line_72_145_150"), strict=True))
LIMIT = float((6*math.ceil(142.5*499)+2*499+2)*(64/96)**2*np.log(64.)/np.log(96.))
OLD = ("ngm6 jh ngm4 fast vector ngm6_guard jh_guard ngm6_safe jh_safe tuned_guard_jh "
       "tuned_clock_jh clock_ngm6 strip drift lean band").split()
EXTRA = ("two", "ngmr", "band_safe")
DETAIL = ("ladder ladder_free ladder160 outward flux flux160 vector strip low_jh low_ngm6 low_line "
          "twin_ngm6 twin_jh twin_jh163 eki square jh ngm6 band tuned_clock_jh micro").split()


def model(family, k, cap, value=1.):
    p = prev.design(k, cap)
    del p["subset"]
    p["method"] = "flux" if family == "ladder" else family
    if family == "ladder":
        p.update(profile="paired")
    if family == "jh":
        p.update(A=value)
    if family == "line":
        p.update(every=4, rate=value, folded=True)
    return p


def entry(tag, p, m):
    return dict(tag=tag, src="kf", main=p, early=dict(p, k=p["k"]*m, cap=.088), baseline=None,
                compressed=True, channels=10 if p["method"] == "ngm6" else 4, multiple=m)


def pool():
    items = []
    def add(f, k, m, c, a=100):
        items.append(entry(f"{f}_{k}_{c}_{a}", model(f, k, c/1000, a/100), m))
    for k, m in ((48, 6), (56, 5), (64, 4), (72, 4), (80, 4)):
        for c in (115, 130, 145, 165, 180):
            add("ladder", k, m, c)
        if k >= 56:
            for c in (130, 145, 165):
                for a in (112, 135, 163, 200, 250):
                    add("jh", k, m, c, a)
                if k <= 72:
                    for r in (100, 150, 200):
                        add("line", k, m, c, r)
    for k, m in ((24, 10), (28, 9), (32, 8)):
        for c in (115, 130, 145, 165):
            add("ngm6", k, m, c)
    output = {items[i]["tag"]: items[i] for i in np.random.default_rng(RNG).permutation(len(items))}
    check(len(output) == 124, "development size")
    return output


def trials(jobs, batches, windows):
    check([r["tag"] for r in batches] == list(jobs) and len(jobs) == 124, "trial sequence")
    pos, data = 0, []
    for row in batches:
        t = row["tag"]
        j = jobs[t]
        lost, r, p = (int(row[k]) for k in ("failed", "requests", "repairs"))
        check(0 <= lost <= 8 and 0 <= r == p <= count(j, 144)*8 and hash_text(row["output"])
              and all(0 < float(row[k]) < math.inf for k in prev.BUDGET)
              and math.isclose(float(row["units"]), 8*charge(j, 144), rel_tol=1.e-13), ("trial", t))
        w = windows[pos:pos+8-lost]
        pos += 8-lost
        starts = [int(v["origin"]) for v in w]
        check(len(w) == 8-lost and starts == [i for i in prev.ORIGINS if i in starts]
              and (0 <= float(row["pooled"]) < math.inf if w else row["pooled"] == ""), ("missing", t))
        for v in w:
            check(v["tag"] == t and all(0 <= float(v[k]) < math.inf for k in
                  ("first_field", "first_velocity", "log_E", "d_E", "d_Z", "energy_abs",
                   "enstrophy_abs", "energy_drift_abs", "enstrophy_drift_abs"))
                  and (0 <= float(v["drop_pool"]) < math.inf if len(w) > 1 else v["drop_pool"] == ""),
                  ("window", t))
        cost = charge(j)
        data.append(dict(tag=t, family=t.split("_")[0], complete=lost == 0, within=cost <= LIMIT,
                    requests=r, first=float(w[0]["first_field"]) if 0 in starts else None,
                    loss=common.loss(w) if not lost else None, work=cost, ratio=cost/LIMIT,
                    seconds=float(row["wall_s"]), device=float(row["device_s"])))
    check(len(windows) == pos, "extra window")
    return data


def select(trial):
    picked = {}
    for family in GROUPS:
        eligible = [r for r in trial if r["family"] == family and r["complete"] and r["within"]]
        if not eligible:
            picked[family] = dict(tag=FALLBACK[family], passed=False)
            continue
        # Two soft preferences, in this order. Never require both unconditionally.
        for criterion in (lambda x: x["requests"] == 0, lambda x: x["first"] <= .35):
            eligible = list(filter(criterion, eligible)) or eligible
        edge = min(r["loss"] for r in eligible)+.002
        _, _, winner = min((r["work"], r["loss"], r["tag"]) for r in eligible if r["loss"] <= edge)
        picked[family] = dict(tag=winner, passed=True)
    return picked


def roster(legacy, original, jobs, selected, fingerprint):
    result = {k: legacy[k] for k in OLD}
    result.update({k: dict(original[k], compressed=False, channels=0) for k in EXTRA})
    for name, family in zip(NAMES, GROUPS, strict=True):
        result[name] = dict(jobs[selected[family]["tag"]], tag=name)
    primary = result["ladder"]
    p, m = primary["main"], primary["multiple"]
    def add(tag, cfg, mul=m):
        result[tag] = entry(tag, cfg, mul)
    add("ladder_free", dict(p, guard=False))
    add("outward", dict(p, profile="outward"))
    standard = (1-.95/math.log(32))**(-1/6)/math.pi
    for name, family, x in (("visible", "visible", 1.), ("flux", "flux", 1.),
                 ("clock_edge", "edge", 1.), ("twin_ngm6", "ngm6", 1.),
                 ("twin_jh", "jh", 2.), ("twin_jh163", "jh", 1.63),
                 ("eki", "jh", 2*(standard/.32)**4), ("square", "jh", 2*(standard/.2958145144)**4),
                 ("line", "line", 1.5)):
        add(name, model(family, p["k"], p["cap"], x))
    for key in ("low_jh", "low_ngm6", "low_line", "twin_ngm6", "twin_jh163"):
        add(key+"_free", dict(result[key]["main"], guard=False), result[key]["multiple"])
    for family in ("ladder", "flux", "jh", "edge"):
        add(family+"160", model(family, 160, .145, 1.63), 2)
    add("micro", model("line", 56, .165, 1.5), 2)
    add("ngm6_border", model("ngm6", 32, .145), 7)
    check(len(result) == 45 and len(DETAIL) == 21, "formal roster size")
    return dict(group=asdict(CASE), seed=prev.SEED, primary="ladder", jobs=list(result.values()),
                comparators=[k for k in result if k != "ladder"], registry=PINS[prev.PREV],
                input_plan=PINS[prev.START], choice=fingerprint, split=PINS["cascade/HOLDOUT.md"],
                settings=selected, budget=LIMIT, detail=DETAIL)

