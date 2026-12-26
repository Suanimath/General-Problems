"""Independent segmented accounting and read-only specialization of pinned CPU audit tools."""
from dataclasses import asdict
from hashlib import sha256
import inspect
import math
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT, EXP = HERE.parent, HERE.parents[1]


def pins(name):
    return {k: h for h, k in (r.split() for r in (HERE/name).read_text().splitlines())}


TOOLS = pins("independent.sha256")
PINS = pins("sources.sha256")
for path, h in TOOLS.items():
    if sha256((EXP/path).read_bytes()).hexdigest() != h:
        raise ImportError("changed independent source "+path)
sys.path.insert(0, str(EXP/"halo"/"independent"))
import registry as prev
from registry import old, host, check, common, np, clock as prior_clock, load, digest, rows, hash_text
import audit_deviator as base
import reserve_fields

CASE = old.reserve.Window("next50", "kf", "train", 64, 0, 50, 499, 99)
CALENDAR = dict(old.reserve.GROUPS, next50=CASE)
check(list(CALENDAR).index(CASE.name) == 4 and len(CASE.chunks()) == 101, "schedule")


def pin_static():
    for key, h in PINS.items():
        if key not in (prev.START, prev.PREV):
            check(digest(EXP/key) == h, ("changed since 058aa73", key))


def clock(job):
    if "multiple" not in job:
        return prior_clock(job)
    p, m = job["main"], job["multiple"]
    k = p["k"]
    check(type(m) is int and 2 <= m <= 10 and type(k) is int and k > 0 and k%4 == 0
          and job["compressed"] is True and job["baseline"] is None and job["src"] == "kf"
          and p["scheme"] == "wide4" and job["early"] == dict(p, k=m*k, cap=.088),
          ("invalid variable prefix", job["tag"]))
    return k, 6


def count(job, t):
    """Integer step after frame t, for either a scalar or a timeline."""
    k, pulse = clock(job)
    return k*(t+np.minimum(t, pulse)*(job.get("multiple", 2)-1))


def block(job, start, frames):
    """Treat each distinct rate as a constant-step trajectory with its own origin."""
    if "multiple" not in job:
        return job, start
    pulse = clock(job)[1]
    check(start >= 0 and frames > 0 and not start < pulse < start+frames, "crosses rate change")
    p = job["early" if start < pulse else "main"]
    return dict(job, main=p, early=None), start if start < pulse else start-pulse


def workload(job, n, start, frames):
    j, offset = block(job, start, frames)
    pair = old.workload(j, n, offset, frames)
    if "multiple" in job:
        # Check the host-graph count against a separate closed form.
        steps = int(count(job, start+frames)-count(job, start))
        calls = steps+9*(offset == 0)
        main = job["main"]
        bracket = (10 if main["method"] == "ngm6" else 4)*calls
        refresh = (steps//4+12*(offset == 0)) if main["method"] == "line" else 0
        # One complex line costs exactly 1/96 here. Keep integer numerators
        # through summation before comparing against the independently rounded price.
        normal = (96*bracket+196*refresh)/96
        check(n == 64 and main["folded"] == bool(refresh) and abs(pair[0]-normal) <= math.ulp(normal)
              and pair[1] == bracket+4*refresh, "segmented pricing")
    return pair


def charge(job, horizon=499):
    k, pulse = clock(job)
    spans = [(0, pulse), (pulse, horizon-pulse)] if pulse else [(0, horizon)]
    return sum(workload(job, 64, *span)[0] for span in spans)


def verify_plans(case, jobs):
    seen = set()
    for tag, job in jobs.items():
        if not job["compressed"]:
            continue
        for t, length in case.blocks():
            j, offset = block(job, t, length)
            key = tag, t < clock(job)[1], t in (0, clock(job)[1]), length
            if key not in seen:
                host.trace(j, case.n, offset, length)
                seen.add(key)
    return len(seen)


def totals(case, jobs):
    out = old.totals(case, {t: j for t, j in jobs.items() if "multiple" not in j})
    for tag, job in jobs.items():
        if "multiple" not in job:
            continue
        graphs = []
        for start, size in case.blocks():
            j, offset = block(job, start, size)
            graphs.append(asdict(old.graph(j, case.n, offset, size)))
        total = {k: sum(v[k] for v in graphs) for k in graphs[0] if k != "width"}
        check(all(g["width"] == 96 for g in graphs) and total["steps"] == count(job, case.horizon)
              and total["calls"] == total["steps"]+18 and total["forward_2d"] == 2*total["calls"],
              ("startup or forward count", tag))
        out[tag] = dict(compressed=True, channels=job["channels"], width=96, multiple=job["multiple"],
                        bracket_forward=2, bracket_inverse=job["channels"]-2, **total)
    return out


def specialize(fn, changes, **bindings):
    """Replace only explicit clock expressions in locked local independent sources."""
    path = Path(inspect.getsourcefile(fn)).resolve()
    check(str(path.relative_to(EXP)) in TOOLS, "unexpected audit module")
    src = inspect.getsource(fn)
    for before, after in changes.items():
        check(src.count(before) == 1, ("clock expression changed", before))
        src = src.replace(before, after)
    env = dict(fn.__globals__, **bindings)
    exec(compile(src, str(path)+"[next50]", "exec"), env)
    return env[fn.__name__]


# The original modules, groups and clocks remain unchanged.
ledger = specialize(old.reserve.ledger, {
    "prefix = 2*k*pulse": "prefix = count(job, pulse)",
    "total = (case.horizon+pulse)*k": "total = count(job, case.horizon)",
    "f/(2*k)": "f/(job.get('multiple', 2)*k)",
    "rate = k*(2 if start < pulse else 1)": "rate = count(job, start+1)-count(job, start)",
}, clock=clock, count=count, workload=workload, GROUPS=CALENDAR)
archive = specialize(old.reserve.archive, {"2026122611+3000+b": "2026122611+4000+b"}, ledger=ledger)
monitor = specialize(old.reserve.monitor, {"k*(right+min(right, pulse))": "count(job, right)"},
                     clock=clock, count=count)
recovered = specialize(reserve_fields.recovered, {
    "k*(steps+np.minimum(steps, pulse))": "count(job, steps)"
}, clock=clock, count=count, monitor=monitor)
remapped = SimpleNamespace(recompute=old.bind(base.prior.recompute, recovered=recovered, clock=clock),
                           registration=base.prior.registration, contrasts=base.prior.contrasts)


class Orders(base.Orders):
    compute = old.bind(base.Orders.compute, prior=remapped)

