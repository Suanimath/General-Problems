"""Rebuild the pre-registered screening and deployment rosters without running a solver."""
from dataclasses import asdict
from itertools import product
import json
import math

from counts import (HERE, ROOT, EXP, CASE, SEED, ORDER, check, digest, hash_text, load,
                    np, rows, price, clock)

PINS = {name: h for h, name in (r.split() for r in (HERE/"sources.sha256").read_text().splitlines())}
PREV = "deviator/locked/reserve.json"
START = "reserve/locked/reserve.json"
CONTROLS = ("ngm6 jh ngm4 fast ngm6_guard jh_guard jh135_head clock_ngm6 tuned_clock_jh "
            "jh_tuned_twin_clock tuned_guard_jh drift strip vector vector_free lean band").split()
SCREEN = "vector ngm6 jh tuned_clock_jh".split()
RULES = ("checker", "oct72", "oct80")
FORMS = ("second", "third", "low")
ORIGINS = (0, 40, 90, 140, 190, 240, 300, 355)
SHUFFLE = 2026122671
TUNING = ("batches.csv", "windows.csv", "selection.csv", "plan.json", "compile.json")
BUDGET = ("wall_s", "device_s", "setup_s", "units")


def canonical(x):
    return json.dumps(x, sort_keys=True, allow_nan=False)


def design(method, rule, formula="second", k=144, cap=.14, A=2.):
    line = method == "line"
    return dict(method=method, k=k, cap=cap, guard=True, rate=1.5 if line else 1., A=A,
                every=4 if line else 1, mapping="clock", scheme="wide4", angular=False,
                folded=line, rule=rule, mode="alternate", formula=formula, aligned=False)


def entrant(tag, p):
    return dict(tag=tag, src="kf", main=p, early=dict(p, k=2*p["k"], cap=.088), baseline=None)


def candidates(controls):
    jobs = [controls[k] for k in SCREEN]
    for rule in RULES:
        for f in FORMS:
            for k, c in product((128, 144, 160), (145, 165)):
                jobs.append(entrant(f"line_{rule}_{f}_{k}_{c}", design("line", rule, f, k, c/1000)))
            for a in (135, 163, 200):
                jobs.append(entrant(f"jh_{rule}_{f}_128_{a}", design("jh", rule, f, 128, .165, a/100)))
        for f in ("cancel", "wide"):
            jobs.append(entrant(f"line_{rule}_{f}_144_145", design("line", rule, f, cap=.145)))
    result = {jobs[i]["tag"]: jobs[i] for i in np.random.default_rng(SHUFFLE).permutation(len(jobs))}
    check(len(result) == 91, "screen size")
    return result


def roster(old, pool, wins, choice):
    jobs = {k: old[k] for k in CONTROLS}
    p = pool[wins["line"] or "line_checker_second_144_145"]["main"]
    selected = {"color": p, "color_jh": pool[wins["jh"] or "jh_checker_second_128_163"]["main"]}
    for r in RULES:
        selected["rep_"+r] = pool[wins["line_"+r] or f"line_{r}_second_144_145"]["main"]
    variants = dict(free=dict(guard=False), fresh=dict(every=1), both=dict(mode="average"),
                    fixed=dict(mode="fixed"), full=dict(rule="full", mode="fixed"),
                    aligned=dict(aligned=True), wide=dict(formula="wide"), cancel=dict(formula="cancel"))
    selected.update({"color_"+t: dict(p, **d) for t, d in variants.items()})
    for name, method, a in (("jh", "jh", 2.), ("jh_tuned", "jh", 1.63),
                            ("drift", "joint", 2.), ("visible", "visible", 2.)):
        selected[name+"_twin"] = dict(p, method=method, folded=False, every=1, rate=1., A=a)
    jobs.update({name: entrant(name, spec) for name, spec in selected.items()})
    check(len(jobs) == 34, "deployment size")
    return dict(group=asdict(CASE), seed=SEED, jobs=list(jobs.values()), primary="color",
                comparators=[k for k in jobs if k != "color"],
                detail="color vector lean band ngm6 jh tuned_clock_jh color_jh".split(),
                input_plan=PINS[START], previous_plan=PINS[PREV], selection=wins, choice=choice)


def gated():
    for rule in RULES:
        p = design("line", rule, cap=.145)
        for form in ORDER:
            yield dict(p, formula=form)
        for change in (dict(mode="fixed"), dict(mode="average"), dict(aligned=True),
                       dict(every=1), dict(guard=False), dict(k=288, cap=.088)):
            yield dict(p, **change)
        for m in ("visible", "jh", "joint"):
            yield design(m, rule, A=1.35 if m == "jh" else 2.)
    for r in ("oct68", "oct70"):
        yield design("line", r, cap=.145)
    for f in ORDER:
        yield dict(design("line", "full", f, cap=.145), mode="fixed")


def gate(log, tests):
    keys = "two_grid.py design.py colors.cu emit.py direct_color.py gatecheck.py probe.py".split()
    check(log["code"] == {k: PINS["alternating/"+k] for k in keys}, "gate provenance")
    configs = list(gated())
    check(canonical(configs) == canonical(log["methods"]) and len(configs) == 49 and len(tests) == 196
          and log["repair"]["count"] == 7 and 0 <= log["repair"]["error"] < 1.e-10,
          "missing gate, stress repair or method")
    limits = dict(colors=5.e-12, pair=5.e-12, high=5.e-10, trajectory=1.e-10)
    inputs = [v["input"] for v in tests[:4]]
    check(len(set(inputs)) == 4 and all(map(hash_text, inputs)), "gate input digests")
    for b, v in enumerate(tests):
        i, j = divmod(b, 4)
        p = configs[i]
        fail = {"checker": 21, "oct72": 29, "oct80": 31}[p["rule"]] if not p["guard"] and j == 2 else 0
        if j == 1:
            fail = 2*p["k"]
        if j == 3 and not p["guard"] and p["rule"] == "checker":
            fail = 38
        check(int(v["case"]) == i and int(v["member"]) == j and v["input"] == inputs[j]
              and int(v["failed_no_prefix"]) == fail and hash_text(v["frame1"])
              and 0 <= int(v["requests"]) <= 16
              and all(0 <= float(v[k]) <= limit for k, limit in limits.items()), ("gate", i, j))
    return {k: max(float(v[k]) for v in tests) for k in limits}


def loss(w):
    """Do each omission directly, with a second pass in the specified summation order."""
    x = np.array([[float(v[k]) for k in ("log_E", "d_E", "d_Z", "drop_pool")] for v in w])
    direct = max(.3*x[i, 3]+np.delete(x[:, :3], i, axis=0).mean(axis=0)@[.5, .1, .1]
                 for i in range(8))
    e, u, z, _ = ((x.sum(axis=0)-x)/7).T
    score = float(np.max(.5*e+.3*x[:, 3]+.1*u+.1*z))
    check(math.isclose(score, direct, rel_tol=1.e-13, abs_tol=1.e-14), "unstable screen score")
    return score


def summarize(pool, batches, windows):
    check([b["tag"] for b in batches] == list(pool), "91-trial chronology")
    reference = price(pool["vector"], 499)
    result = []
    pos = 0
    for b in batches:
        tag = b["tag"]
        j = pool[tag]
        p = j["main"] or {}
        family = p["method"] if p.get("formula") in FORMS else "control"
        failed, repairs, requests = (int(b[k]) for k in ("failed", "repairs", "requests"))
        k, pulse = clock(j)
        check(0 <= failed <= 8 and 0 <= repairs <= requests <= 8*k*(144+pulse)
              and (not j["main"] or repairs == requests*int(p["guard"]))
              and hash_text(b["output"]) and all(0 < float(b[key]) < math.inf for key in BUDGET)
              and math.isclose(float(b["units"]), 8*price(j, 144), rel_tol=2.e-12), ("trial", tag))
        w = windows[pos:pos+8-failed]
        pos += 8-failed
        origins = [int(row["origin"]) for row in w]
        check(len(origins) == 8-failed and origins == [i for i in ORIGINS if i in origins]
              and (0 <= float(b["pooled"]) < math.inf if w else b["pooled"] == ""),
              ("incomplete windows", tag))
        for v in w:
            check(v["tag"] == tag and all(0 <= float(v[key]) < math.inf for key in
                  ("first_field", "first_velocity", "log_E", "d_E", "d_Z", "energy_abs",
                   "enstrophy_abs", "energy_drift_abs", "enstrophy_drift_abs"))
                  and (0 <= float(v["drop_pool"]) < math.inf if len(w) > 1 else v["drop_pool"] == ""),
                  ("malformed window", tag))
        first = float(w[0]["first_field"]) if 0 in origins else None
        score = None if failed else loss(w)
        fraction = price(j, 499)/reference
        eligible = not failed and family != "control" and not requests and first <= .35 and fraction <= .75
        result.append(dict(tag=tag, family=family, rule=p.get("rule", "original"),
                           complete=not failed, requests=requests, first=first, loss=score,
                           fraction=fraction, eligible=eligible,
                           **{key: float(b[key]) for key in ("units", "wall_s", "device_s")}))
    check(pos == len(windows), "unclaimed windows")
    return result


def winners(summary):
    picks = {}
    for family, r in product(("line", "jh"), (None, *RULES)):
        group = [v for v in summary if v["eligible"] and v["family"] == family and
                 (r is None or v["rule"] == r)]
        chosen = None
        if group:
            limit = min(v["loss"] for v in group)+.002
            chosen = min((v["fraction"], v["loss"], v["tag"]) for v in group if v["loss"] <= limit)[2]
        picks[family+("_"+r if r else "")] = chosen
    return picks


def compare_selection(summary, published):
    for v, p in zip(summary, published, strict=True):
        check(v.keys() == p.keys(), "selection columns")
        for k, x in v.items():
            if type(x) is float:
                ok = math.isclose(x, float(p[k]), rel_tol=2.e-12, abs_tol=1.e-15)
            else:
                ok = p[k] == ("" if x is None else str(x))
            check(ok, ("selection mismatch", v["tag"], k, x, p[k]))


def sources(spec):
    local = {name: digest(EXP/name) for name in PINS}
    check(local == PINS, ("source changed since c1d9aa7", [k for k in local if local[k] != PINS[k]]))
    if spec is None:
        return
    names = ["alternating/validation/validation."+x for x in ("json", "csv")]
    names += ["reserve/tuning/"+k for k in (*TUNING[:-1], "choice.json")]
    source = {k: v for k, v in PINS.items() if k.startswith(("alternating/", "reserve/", "deviator/"))
              and k.split("/")[-1] not in ("campaign_color.py", "SPACE.md", "roster_color.py")
              and k != "alternating/REGISTER.md"}
    source.update({k: digest(EXP/k) for k in names})
    stamped = dict(PINS, **source)
    for k in (*TUNING, "choice.json"):
        stamped["alternating/tuning/"+k] = digest(ROOT/"tuning"/k)
    for name, sha in stamped.items():
        key = name.removeprefix("transport/") if name.startswith("transport/") else "../"+name
        check(spec["code"].get(key) == sha, ("entry missing from forecast seal", name))
    return source


def registration(spec, cfg, previous):
    dev, gate_dir = ROOT/"tuning", ROOT/"validation"
    evidence = sources(spec)
    log = load(gate_dir/"validation.json")
    limits = gate(log, rows(gate_dir/"validation.csv"))
    plan, choice = load(dev/"plan.json"), load(dev/"choice.json")
    pool = candidates(previous)
    prior = load(EXP/"reserve/tuning/plan.json")
    check(hash_text(prior["input"]) and prior["origins"] == list(ORIGINS), "validation reference")
    expected = dict(seed=SHUFFLE, origins=list(ORIGINS), horizon=144, burn=40,
                    entrants=list(pool.values()), fields=prior["input"], source=evidence,
                    hardware=plan["hardware"])
    check(canonical(plan) == canonical(expected), "screen setup or previous validation input")
    for m in (spec["hardware"], plan["hardware"], log["hardware"]):
        check(m["precision"] == "float64/complex128" and m["device"] == spec["hardware"]["device"]
              and m["shared"] is True, "different device, precision or sharing declaration")
    batches = rows(dev/"batches.csv")
    trial = summarize(pool, batches, rows(dev/"windows.csv"))
    compare_selection(trial, rows(dev/"selection.csv"))
    picks = winners(trial)
    budget = {k: sum(float(b[k]) for b in batches) for k in BUDGET}
    fingerprints = {k: digest(dev/k) for k in TUNING}
    check(choice == dict(winners=picks, budget=budget, fingerprints=fingerprints), "winner or budget")
    h = digest(dev/"choice.json")
    check(canonical(cfg) == canonical(roster(previous, pool, picks, h))
          == canonical(spec["config"]), "deployed roster differs from selection")
    compile_s = load(dev/"compile.json")["shared_s"]
    check(all(0 <= x < math.inf for x in (compile_s, spec["compile_s"], spec["prepare_s"])),
          "shared preparation or compilation cost")
    return dict(previous_plan=PINS[PREV], selected=picks, choice=h, gate_max=limits, gate_rows=196,
                tuned=91, eligible={g: sum(v["eligible"] and v["family"] == g for v in trial)
                                   for g in ("line", "jh")},
                fallback=[k for k, v in picks.items() if v is None], tuning_budget=budget,
                tuning_shared_compile_s=compile_s, dev_input=prior["input"], hardware=spec["hardware"],
                same_metadata=(plan["hardware"] == log["hardware"] == spec["hardware"]))
