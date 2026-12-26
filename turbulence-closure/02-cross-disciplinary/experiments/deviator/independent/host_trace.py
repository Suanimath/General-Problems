"""Static host graph check. Extract only plan creation and launch methods, no GPU code."""
import ast
from functools import lru_cache
from types import SimpleNamespace

from recount import HERE, EXPERIMENTS, Graph, check, graph, layout
import numpy as np

CUDA = EXPERIMENTS/"climate"/"cuda"
STEP = EXPERIMENTS/"transport"/"propagate.py"
CODES = {"line": -3, "fast": -3, "stage": -4, "balance": -5, "ring": -6,
         "bare": 1, "visible": 0, "ngm4": 2, "ngm6": 3, "leith": 4, "jh": 5, "exponential": 6}


def definition(path, name, parent=None):
    tree = ast.parse(path.read_text())
    if parent:
        [tree] = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == parent]
    [function] = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
    return function


def no_kernel(*args, **kw):
    pass


class Recorder:
    def __init__(self, model, n, preset, spin):
        self.model = model
        self.code = CODES[model]
        self.n = n
        self.ring = self.code < 0 and self.code != -5
        self.m = 25*n//16 if self.ring and model != "line" else 3*n//2
        self.spin = spin
        self.preset = SimpleNamespace(**(preset or {}))
        self.charges = []
        self.plan()
        self.nf = self.charges[0][0]
        self.stress = np.zeros(1)
        self.protect = "radial"
        self.kernels = {"thirds": no_kernel}
        self.forward_count = self.inverse_count = self.lines_count = 0
        self.calls = self.gates = 0

    def __getattr__(self, field):
        # Buffer placeholders and unused dimensions for kernels which never run.
        return 1

    def make_fft(self, f, forward):
        def emit(*unused):
            if forward:
                self.forward_count += f
            else:
                self.inverse_count += f
        return emit

    def launch(self, name, *args):
        self.calls += name == "contract"
        self.gates += name == "gate_prep"

    def line_transform(self, *_):
        self.lines_count += 4


@lru_cache(None)
def recorder(family):
    # Only trusted local source. Do not import the CUDA modules, instantiate
    # device code or evaluate any statements supplied by a run or a job.
    batch = CUDA/"batch.py"
    init = definition(batch, "__init__", "Batch")
    layers = [node for node in ast.walk(init) if isinstance(node, ast.Assign)
              and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
              and node.value.func.attr == "make_fft"]
    layers.sort(key=lambda node: node.lineno)
    check([ast.unparse(node.targets[0]) for node in layers] ==
          ["self.back", "self.forward", "self.inv2", "self.fwd2"], "unexpected FFT layout")
    plan = ast.parse("def plan(self):\n nf=1\n if self.ring: pass").body[0]
    gate = plan.body.pop()
    gate.body = layers[2:]
    plan.body += layers[:2]+[gate]
    tree = ast.parse("class Probe(Recorder): pass")
    body = [definition(HERE.parent/"engine.py", "make_fft", "Reduced"), plan]
    if family == "transport":
        body += [definition(STEP, name, "Four") for name in ("boot", "regular", "advance", "bracket")]
    else:
        base = (CUDA/"envelope.py", "Protected") if family == "guard" else (batch, "Batch")
        body += [definition(batch, "stage", "Batch"), definition(base[0], "advance", base[1])]
    tree.body[0].body = body
    tree.body.insert(0, definition(HERE.parent/"generate.py", "degree"))
    constants = dict(Recorder=Recorder, BETA=[0.]*5, np=np, D=float)
    exec(compile(ast.fix_missing_locations(tree), "host_graph", "exec"), constants)
    return constants["Probe"]


def trace(job, n, start, frames):
    method, inv, fwd, k, pulse = layout(job)
    old = job["baseline"]
    cfg = job["early" if start < pulse else "main"]
    family = old["family"] if old else "transport"
    model = method if old else ("fast" if method == "ring" else
        method if method in ("line", "jh", "ngm4", "ngm6") else "visible")
    probe = recorder(family)(model, n, cfg, fwd == 2)
    check(probe.charges[:2] == [(inv, False), (fwd, True)], "configured channels")
    size = k*frames*(2 if start < pulse else 1)
    if old:
        for _ in range(size):
            probe.advance()
    else:
        for step in range(0, size, 4):
            (probe.boot if step == 0 and start in (0, pulse) else probe.regular)()
    got = Graph(probe.m, size, probe.calls, probe.gates, probe.inverse_count,
                probe.forward_count, probe.lines_count)
    check(graph(job, n, start, frames) == got, ("host trace", job["tag"], start, got))
    return got


def verify_plans(case, jobs):
    """Count every distinct block shape, including both multistep starters."""
    count = 0
    for job in jobs.values():
        if not job["compressed"]:
            continue
        pulse = layout(job)[-1]
        seen = set()
        for start, frames in case.blocks():
            key = start < pulse, start in (0, pulse), frames
            if key not in seen:
                trace(job, case.n, start, frames)
                count += 1
                seen.add(key)
    return count
