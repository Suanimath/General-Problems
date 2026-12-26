"""Independently reconstruct Halo's CPU-readable evidence, gate and 24→36 roster."""
from dataclasses import asdict
from itertools import product
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT, EXP = HERE.parent, HERE.parents[1]
sys.path.insert(0, str(EXP/"alternating"/"independent"))
import selection as common
from selection import PREV, START, TUNING, ORIGINS, BUDGET, canonical
from counts import CASE, SEED, old, host, check, clock, digest, hash_text, load, np, rows

PINS = {k: h for h, k in (r.split() for r in (HERE/"sources.sha256").read_text().splitlines())}
SELECTION = 2026122690
SUBSETS = ("odd", "upper", "bare")
GROUPS = (("kf", 64, 490, 256), ("case1", 128, 100, 1024))
CONTROLS = ("ngm6 jh ngm4 fast vector vector_free ngm6_guard jh_guard ngm6_safe jh_safe "
            "tuned_guard_jh tuned_clock_jh jh_tuned_twin_clock clock_ngm6 strip drift lean band").split()
DETAIL = ("halo vector bare odd_flux bare_flux flux160 odd_scaled odd_jh bare_jh bare_jh163 "
          "twin_ngm6 lean strip").split()
FIT = ("layers.csv", "check.csv", "calibration.csv", "validation.csv", "moments.npz")


def pin_static():
    # The two inherited plans are checked separately, never opened by the synthetic tests.
    for name, h in PINS.items():
        if name not in (PREV, START):
            check(digest(EXP/name) == h, ("changed since 63ada28", name))


def sources(spec):
    for name in (START, PREV):
        check(digest(EXP/name) == PINS[name], ("prior lock", name))
    keep = {"transport/"+p for p in ("executor.py", "propagate.py", "contract.py", "law.py",
            "lowcost.cu", "angular.py", "profile_fit.py", "device_fit.py")}
    dev = {k: h for k, h in PINS.items() if k in keep or k.startswith(("deviator/", "reserve/"))
           or (k.startswith("halo/") and k[5:] not in ("REGISTER.md", "run_memory.py", "roster_memory.py"))}
    for folder, files in (("halo/fit", (*FIT, "provenance.json")),
                          ("halo/validation", ("proof.json", "records.csv")),
                          ("reserve/tuning", (*TUNING[:-1], "choice.json")),
                          ("transport/fit", ("layers.csv", "angular.csv", "splitting.csv",
                                             "calibration_cost.csv"))):
        dev.update({folder+"/"+f: digest(EXP/folder/f) for f in files})
    tune = {"halo/tuning/"+f: digest(ROOT/"tuning"/f) for f in (*TUNING, "choice.json")}
    for name, h in (PINS | dev | tune).items():
        rel = name[10:] if name.startswith("transport/") else "../"+name
        check(spec["code"].get(rel) == h, ("forecast provenance", rel))
    return dev


def design(k, cap, rate=1.):
    return dict(method="joint", k=k, cap=cap, guard=True, rate=rate, A=2., every=1,
                mapping="clock", scheme="wide4", angular=False, folded=False, subset="odd")


def entry(tag, p):
    j = common.entrant(tag, p)
    if not p["cap"]:
        j["early"]["cap"] = 0.
    return j


def candidates():
    configs = [entry(f"odd{k}_{c}_{r}", design(k, c/1000, r/100))
               for k, c, r in product((112, 128, 144), (145, 165), (100, 125, 150, 175))]
    return {configs[i]["tag"]: configs[i] for i in np.random.default_rng(SELECTION).permutation(24)}


def roster(previous, selected, passed, fingerprint):
    jobs = {tag: previous[tag] for tag in CONTROLS}
    p = selected["main"]
    changes = dict(halo={}, halo_free=dict(guard=False), halo_unit=dict(rate=1.),
                   halo_angle=dict(angular=True), upper=dict(subset="upper"), bare=dict(subset="bare"))
    for s in ("odd", "bare"):
        for suffix, op in (("flux", dict(method="flux")), ("scaled", dict(method="visible")),
                           ("galerkin", dict(method="visible", cap=0., guard=False)),
                           ("jh", dict(method="jh")), ("jh163", dict(method="jh", A=1.63))):
            changes[s+"_"+suffix] = dict(op, rate=1., subset=s)
    jobs.update({k: entry(k, dict(p, **v)) for k, v in changes.items()})
    jobs["flux160"] = entry("flux160", dict(design(160, .145), method="flux", subset="bare"))
    src = previous["clock_ngm6"]
    main = dict(src["main"], k=p["k"], cap=p["cap"], scheme="wide4", guard=True)
    jobs["twin_ngm6"] = dict(src, tag="twin_ngm6", main=main, early=dict(main, k=2*p["k"], cap=.088))
    check(len(jobs) == 36 and src["channels"] == 10, "deployment")
    return dict(group=asdict(CASE), seed=SEED, jobs=list(jobs.values()), primary="halo",
                comparators=[k for k in jobs if k != "halo"], detail=DETAIL, input_plan=PINS[START],
                vector_plan=PINS[PREV], selected=selected["tag"], passed=passed, choice=fingerprint)


def gates(n):
    p = design(144 if n == 64 else 112, .145, 1.5 if n == 64 else 1.)
    for subset in SUBSETS:
        for m in ("joint", "flux", "visible", "jh"):
            yield dict(p, subset=subset, method=m, rate=p["rate"] if m == "joint" else 1.)
        yield dict(p, subset=subset, angular=True)
    yield dict(p, method="visible", cap=0., rate=1.)
    yield dict(p, method="jh", rate=1., A=1.63)
    yield dict(p, guard=False)
    if n == 64:
        yield dict(p, k=288, cap=.088)


def gate(tests):
    limits = dict(rhs=5.e-12, rhs_hidden=5.e-11, all_history=1.e-10, observed=1.e-10,
                  history_hidden=5.e-10)
    exp = ((s, n, p, j) for s, n, *_ in GROUPS for p in gates(n) for j in range(3))
    fields = {}
    for v, (s, n, p, j) in zip(tests, exp, strict=True):
        inputs = fields.setdefault((s, j), v["input"])
        check(hash_text(inputs) and inputs == v["input"] and 0 <= int(v["requests"]) <= 12
              and all(v[k] == str(x) for k, x in dict(p, src=s, n=n, member=j).items())
              and all(0 <= float(v[k]) <= b for k, b in limits.items())
              and (p["subset"] != "bare" or float(v["rhs_hidden"]) == float(v["history_hidden"]) == 0),
              ("validation gate", s, n, p, j))
    check(len(tests) == 111 and len(set(fields.values())) == 6, "gate inputs/count")
    return {k: max(float(r[k]) for r in tests) for k in limits}


def summarize(pool, batches, windows):
    check([b["tag"] for b in batches] == list(pool) and len(pool) == 24, "screen chronology")
    summary, pos = [], 0
    for b in batches:
        tag = b["tag"]
        k = pool[tag]["main"]["k"]
        failed, repairs, requests = (int(b[x]) for x in ("failed", "repairs", "requests"))
        units = float(8*4*(150*k+18))
        check(0 <= failed <= 8 and 0 <= requests == repairs <= 8*150*k and hash_text(b["output"])
              and float(b["units"]) == units and all(0 < float(b[x]) < math.inf for x in BUDGET),
              ("screen ledger", tag))
        group = windows[pos:pos+8-failed]
        pos += 8-failed
        origins = [int(v["origin"]) for v in group]
        check(len(group) == 8-failed and origins == [i for i in ORIGINS if i in origins]
              and (0 <= float(b["pooled"]) < math.inf if group else b["pooled"] == ""),
              ("missing windows", tag))
        for v in group:
            check(v["tag"] == tag and all(0 <= float(v[x]) < math.inf for x in
                  ("first_field", "first_velocity", "log_E", "d_E", "d_Z", "energy_abs",
                   "enstrophy_abs", "energy_drift_abs", "enstrophy_drift_abs"))
                  and (0 <= float(v["drop_pool"]) < math.inf if len(group) > 1 else v["drop_pool"] == ""),
                  ("screen window", tag))
        first = float(group[0]["first_field"]) if 0 in origins else None
        summary.append(dict(tag=tag, complete=not failed, requests=requests, first=first,
                            loss=None if failed else common.loss(group), units=units,
                            eligible=not failed and not requests and first <= .35,
                            wall_s=float(b["wall_s"]), device_s=float(b["device_s"])))
    check(pos == len(windows), "unclaimed window")
    return summary


def winner(summary):
    eligible = [v for v in summary if v["eligible"]]
    if not eligible:
        return "odd144_145_150", False
    cap = min(v["loss"] for v in eligible)+.002
    return min((v["units"], v["loss"], v["tag"]) for v in eligible if v["loss"] <= cap)[2], True


def registration(spec, cfg, previous):
    from calibration import replay
    evidence = sources(spec)
    dev, gate_dir = ROOT/"tuning", ROOT/"validation"
    calib, hw = replay(ROOT/"fit", EXP/"transport"/"fit")
    log = load(gate_dir/"proof.json")
    refs = {k: PINS["halo/"+k] for k in ("padded.py", "physical.py", "lattice.py", "identify.py",
                                        "validate_memory.py")}
    check(log["code"] == refs and log["fit"] == evidence["halo/fit/provenance.json"]
          and log["records"] == evidence["halo/validation/records.csv"] and log["size"] == 111,
          "gate provenance")
    expected=[]
    for s,k in (("kf",144),("kf",288),("case1",112)):
        failed=[2*k if s=="kf" else 0,0,0]
        expected.append(dict(src=s,k=k,host=failed,device=failed,injected=k+1))
    check(log["restarts"]==expected, "wrong end-of-period or injected failure")
    limits = gate(rows(gate_dir/"records.csv"))
    pool, plan = candidates(), load(dev/"plan.json")
    ref = load(EXP/"reserve/tuning/plan.json")
    check(ref["origins"] == list(ORIGINS) and hash_text(ref["input"]), "developer fields")
    expected = dict(entrants=list(pool.values()), origin=list(ORIGINS), horizon=144, burn=40,
                    seed=SELECTION, fields=ref["input"], sources=evidence, hardware=plan["hardware"])
    check(canonical(expected) == canonical(plan), "development plan")
    hardware = [plan["hardware"], hw, log["hardware"], spec["hardware"]]
    for m in hardware:
        check(m["precision"] == "float64/complex128" and m["device"] == hardware[-1]["device"]
              and m["shared"] is True, "device, precision or sharing")
    batches = rows(dev/"batches.csv")
    summary = summarize(pool, batches, rows(dev/"windows.csv"))
    common.compare_selection(summary, rows(dev/"selection.csv"))
    tag, passed = winner(summary)
    budget = {k: sum(float(v[k]) for v in batches) for k in BUDGET}
    check(canonical(load(dev/"choice.json")) == canonical(dict(tag=tag, passed=passed, budget=budget,
          files={k: digest(dev/k) for k in TUNING})), "selection evidence")
    h = digest(dev/"choice.json")
    check(canonical(cfg) == canonical(spec["config"]) == canonical(roster(previous, pool[tag], passed, h)),
          "roster != fixed design")
    compile_s = load(dev/"compile.json")["shared_s"]
    check(all(0 <= t < math.inf for t in (compile_s, spec["compile_s"], spec["prepare_s"])),
          "shared time")
    return dict(vector_plan=PINS[PREV], selected=tag, passed=passed, choice=h, gate_rows=111,
                gate_max=limits, calibration=calib, tuned=24, eligible=sum(v["eligible"] for v in summary),
                windows=sum(8-int(v["failed"]) for v in batches), tuning_budget=budget,
                tuning_shared_compile_s=compile_s, dev_input=ref["input"], hardware=hardware[-1],
                same_metadata=all(hardware[0] == m for m in hardware[1:]))
