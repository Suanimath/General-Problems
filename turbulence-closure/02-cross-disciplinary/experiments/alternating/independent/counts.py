"""Independent FFT pricing and CPU-only call tracing for the two-color contest."""
import ast
from dataclasses import dataclass, asdict
from functools import lru_cache
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
sys.path.insert(0, str(EXP/"deviator"/"independent"))
import recount as old
import host_trace as host
from reserve_checks import CASE, SEED, check, digest, rows, load, hash_text, np, clock

ROOT = HERE.parent
WIDTH = dict(checker=48, oct72=72, oct80=80, full=96)
ORDER = dict(wide=4, cancel=5, second=6, third=7, low=9)


@dataclass(frozen=True)
class Calls:
    steps: int
    startup_steps: int
    color_evaluations: int
    advection_inverse: int
    advection_forward: int
    refreshes: int
    gate_inverse_96: int
    complex_lines_96: int

    def price(self, width):
        single = (width/96)**2 * math.log(width)/math.log(96)
        fixed = (self.advection_inverse+self.advection_forward)*single + self.gate_inverse_96
        return fixed+self.complex_lines_96/96, fixed+self.complex_lines_96/2


def count(job, n, start, frames):
    k, pulse = clock(job)
    check(n == 64 and pulse == 6 and frames > 0 and start >= 0
          and not start < pulse < start+frames, "invalid color block")
    p = job["early" if start < pulse else "main"]
    steps = frames*p["k"]
    boot = 4*math.ceil((ORDER[p["formula"]]-1)/4) if start in (0, pulse) else 0
    line = p["method"] == "line"
    check(p["mode"] in ("alternate", "average", "fixed") and p["every"] in (1, 4)
          and p["folded"] is line and steps >= boot, "invalid evaluator")
    colors = (4*boot*(1 if p["mode"] == "fixed" else 2)
              + (steps-boot)*(2 if p["mode"] == "average" else 1))
    planes = colors*(4 if p["rule"] == "checker" else 2)
    gates = 4*boot + (steps-boot)//p["every"] if line else 0
    return Calls(steps, boot, colors, planes, planes, gates, 2*gates, 4*gates)


def workload(job, n, start, frames):
    if "compressed" in job:
        return old.workload(job, n, start, frames)
    return count(job, n, start, frames).price(WIDTH[job["main"]["rule"]])


def price(job, horizon):
    pulse = clock(job)[1]
    spans = ((0, pulse), (pulse, horizon-pulse)) if pulse else ((0, horizon),)
    return sum(workload(job, 64, a, b)[0] for a, b in spans)


def totals(case, jobs):
    result = old.totals(case, {t: j for t, j in jobs.items() if "compressed" in j})
    for tag, job in jobs.items():
        if tag not in result:
            data = [asdict(count(job, case.n, *b)) for b in case.blocks()]
            result[tag] = dict(width=WIDTH[job["main"]["rule"]],
                               **{k: sum(v[k] for v in data) for k in data[0]})
    return result


# Phase one runs the independent ledger with a local replacement for its cost function.
archive = old.bind(old.reserve.archive, ledger=old.bind(old.reserve.ledger, workload=workload))


class Recorder(host.Recorder):
    """One virtual batch member. Record plans and actual per-step color choices."""
    batch = 1

    def plan(self):
        self.plans = []
        self.steps_seen = []
        self.colors = []
        self.back, self.forward = self.make_fft(1, False), self.make_fft(1, True)
        if self.ring:
            self.inv2, self.fwd2 = self.make_fft(2, False), self.make_fft(2, True)

    def launch(self, name, *args):
        if name == "populate":
            self.colors.append(args[3])
        elif name == "clock_finish":
            self.steps_seen.append(tuple(self.colors))
            self.colors.clear()
        super().launch(name, *args)


@lru_cache(None)
def recorder():
    # The caller pins local source bytes before AST extraction. No Python module
    # with a GPU dependency and no text supplied by an archive is imported.
    body = ("make_fft", "update_layer", "evaluate", "store", "advance", "boot", "regular")
    tree = ast.parse("class Probe(Recorder): pass")
    tree.body[0].body = [host.definition(ROOT/"two_grid.py", m, "Interlaced") for m in body]
    # Exercise the real frame loop too. Exclude timing, allocation and device transfers.
    run = host.definition(ROOT/"two_grid.py", "run", "Interlaced")
    [step] = [node for node in ast.walk(run) if isinstance(node, ast.For)
              and ast.unparse(node.target) == "t"]
    driver = ast.parse("def drive(self, frames): pass").body[0]
    driver.body = [step]
    tree.body[0].body.append(driver)
    def fft(width, planes, stream, forward):
        def call(*unused):
            if forward:
                stream.forward_count += planes
            else:
                stream.inverse_count += planes
        return call
    env = dict(Recorder=Recorder, FFT=fft, D=float, np=np, N=64)
    exec(compile(tree, "color_host", "exec"), env)
    return env["Probe"]


def trace(job, n, start, frames):
    expected = count(job, n, start, frames)
    p = job["early" if start < 6 else "main"]
    m = WIDTH[p["rule"]]
    tiles = 2 if m == 48 else 1
    model = p["method"] if p["method"] in ("line", "jh") else "visible"
    # The virtual FFT plan uses self.stream as its recorder, including during init.
    obj = recorder().__new__(recorder())
    obj.stream = obj
    obj.__init__(model, n, dict(p, start=expected.startup_steps, width=m, tiles=tiles), True)
    required = [(m, tiles*2, f) for f in (False, True)]
    if model == "line":
        required.extend([(96, 2, f) for f in (False, True)])
    check(obj.charges == required, "color transform plan")
    obj.k, obj.restart = p["k"], start in (0, 6)
    obj.boot_graph = obj.graph = None
    obj.snapshot = host.no_kernel
    obj.drive(frames)
    for i, colors in enumerate(obj.steps_seen):
        rk = i < expected.startup_steps
        first = i%2 if p["mode"] == "alternate" else 0
        both = p["mode"] == "average" or (rk and p["mode"] == "alternate")
        sequence = (first, 1-first) if both else (first,)
        check(colors == sequence*(4 if rk else 1), ("wrong phase", job["tag"], start, i))
    observed = Calls(len(obj.steps_seen), expected.startup_steps, sum(map(len, obj.steps_seen)),
                     obj.inverse_count-2*obj.gates, obj.forward_count, obj.gates, 2*obj.gates,
                     obj.lines_count)
    check(observed == expected, ("host trace", job["tag"], start, observed, expected))


def verify_plans(case, jobs):
    legacy = {t: j for t, j in jobs.items() if "compressed" in j}
    result = host.verify_plans(case, legacy)
    for tag, job in jobs.items():
        if tag in legacy:
            continue
        seen = set()
        for start, frames in case.blocks():
            key = start < 6, start in (0, 6), frames
            if key not in seen:
                trace(job, case.n, start, frames)
                result += 1
                seen.add(key)
    return result
