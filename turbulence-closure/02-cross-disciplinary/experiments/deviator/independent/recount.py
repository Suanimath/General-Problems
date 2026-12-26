"""Count actual transform multiplicities with no solver or GPU imports."""
from dataclasses import dataclass, asdict
import math
from pathlib import Path
import sys
from types import CodeType, FunctionType

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[1]
sys.path.insert(0, str(EXPERIMENTS/"reserve"/"independent"))
import reserve_checks as reserve
from audit_ledger import clock, check, workload as uncompressed

CLASSIC = {"bare", "visible", "jh", "ngm4", "ngm6", "fast", "line", "ring",
           "stage", "balance", "leith", "exponential"}
MULTISTEP = {"visible", "edge", "jh", "positive", "flux", "joint",
             "line", "ring", "ngm4", "ngm6"}


def layout(job):
    """Channels price only a single bracket, not its gates or startup."""
    enabled, width = job["compressed"], job["channels"]
    check(type(enabled) is bool and type(width) is int, "typed compression indicators")
    k, prefix = clock(job)
    if not enabled:
        check(width == 0, "uncompressed cost label must be zero")
        return None
    old = job["baseline"]
    if old:
        method = old["model"]
        check(old["family"] in ("cn", "guard") and method in CLASSIC and
              not old.get("edge", False) and not old.get("atten", 0.) and
              not (old["family"] == "guard" and method == "exponential"),
              "unsupported compressed baseline")
    else:
        p = job["main"]
        method = p["method"]
        check(method in MULTISTEP and p["every"] in (1, 2, 4)
              and (not p["folded"] or method == "line")
              and (p["every"] == 1 or (method in ("line", "ring") and p["scheme"] != "rk4")),
              "unsupported compressed bracket")
    degree = {"ngm6": 3, "ngm4": 2}.get(method, 0)
    backward = 2*(1+degree)
    forward = width-backward
    check(forward in (2, 2+degree), ("invalid forward count", job["tag"], width))
    return method, backward, forward, k, prefix


@dataclass(frozen=True)
class Graph:
    width: int
    steps: int
    calls: int
    refreshes: int
    inverse_2d: int
    forward_2d: int
    complex_1d: int

    def equivalent(self, n):
        # Four one-dimensional complex lines replace two 2D real forwards.
        ref = 3*n//2
        weight = (self.width/ref)**2 * math.log(self.width)/math.log(ref)
        both = self.inverse_2d + self.forward_2d
        return ((both+self.complex_1d/self.width)*weight,
                (both+self.complex_1d/2)*weight)


def graph(job, n, start, frames):
    """One continuous block of a compressed trajectory, excluding initial compilation."""
    method, inverse, forward, k, prefix = layout(job)
    check(start >= 0 and frames > 0 and not start < prefix < start+frames, "bad block")
    steps = k*frames*(2 if start < prefix else 1)
    width = 25*n//16 if method in ("ring", "fast", "stage") else 3*n//2
    gated = method in ("line", "ring", "fast", "stage")
    if job["baseline"]:
        calls = 5*steps
        gates = steps*(5 if method == "stage" else 1) if gated else 0
        folded = False
    else:
        p = job["early" if start < prefix else "main"]
        # In Four.boot the first three calls to advance() are 4-stage RK,
        # the fourth uses the regular scheme. All four refresh on every stage.
        boot = int(start in (0, prefix))
        groups = steps//4
        check(groups >= boot and steps == 4*groups, "four-step graph")
        stages = 4 if p["scheme"] == "rk4" else 1
        calls = (12+stages)*boot + 4*stages*(groups-boot)
        gates = ((12+stages)*boot + (4//p["every"])*stages*(groups-boot)) if gated else 0
        folded = p["folded"]
    return Graph(width, steps, calls, gates, inverse*calls+2*gates,
                 forward*calls + (0 if folded else 2*gates), 4*gates if folded else 0)


def workload(job, n, start, frames):
    if not job["compressed"]:
        layout(job)
        return uncompressed(job, n, start, frames)
    return graph(job, n, start, frames).equivalent(n)


def totals(case, jobs):
    result = {}
    for tag, job in jobs.items():
        shape = layout(job)
        row = {"compressed": job["compressed"], "channels": job["channels"]}
        if shape:
            data = [asdict(graph(job, case.n, a, b)) for a, b in case.blocks()]
            widths = {d.pop("width") for d in data}
            check(len(widths) == 1, "inconsistent grid")
            row.update(width=widths.pop(), bracket_inverse=shape[1], bracket_forward=shape[2],
                       **{k: sum(d[k] for d in data) for k in data[0]})
        result[tag] = row
    return result


def bind(fn, **bindings):
    """Local dependency injection for legacy helpers without callback arguments."""
    def names(code):
        yield from code.co_names
        for nested in code.co_consts:
            if isinstance(nested, CodeType):
                yield from names(nested)
    check(not fn.__closure__ and set(bindings) <= (set(names(fn.__code__)) & fn.__globals__.keys()),
          "legacy API changed")
    return FunctionType(fn.__code__, {**fn.__globals__, **bindings}, fn.__name__, fn.__defaults__)


# Both originals and their modules remain untouched. No run-time text evaluation.
ledger = bind(reserve.ledger, workload=workload)
archive = bind(reserve.archive, ledger=ledger)
