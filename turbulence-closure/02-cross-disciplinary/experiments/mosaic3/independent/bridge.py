"""Load the pinned offline verifiers in a private namespace, parameterizing only dimensions."""
import ast
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import importlib.util
import inspect
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SECOND = HERE.parents[1]/"mosaic2"/"independent"
# contract.py also pins every first-round module it imports.
BACKEND = {
    "contract.py": "97658ccca06c2c96a5075106984613a3f601aa01919dd91e58dfa099b8519c5f",
    "assess.py": "afad6c2f20b609dda3ab74176e786e4be4ef84ca344d08ebf906ea18f3b32562",
    "replay.py": "b31ee17d648ff3ba99bb97d068593bb0dc38b4c5bdba4a1b1bc5516ae04b50b7",
    "trace.py": "7213a5c6e5665cbdc7db3fb252e1a491f3e0609d822a461e5ab387361211ff40",
    "selftest.py": "37709c2dbf25adf4bfff559a68b78249eff604432bfce0d2b1d30e5c03683462",
    "verify.py": "81cf3c22da2ca903a9ca3d9038cde0a8483eec520a9a6539ed7ea492eae3736c",
    "pins.json": "103bac66d54d43af7121f58b9fe24c9f3a7c52d3e56dcd5dc78221a6f49b36fe",
}
for path, expected in BACKEND.items():
    if sha256((SECOND/path).read_bytes()).hexdigest() != expected:
        raise ValueError(f"modified offline verifier dependency {path}")


def offline(work):
    """Use in the two synthetic checks only, before importing any solver harness."""
    root = work/"mosaic"
    paths = [root/d for d in ("predictions", "predictions2", "predictions3")]
    paths += [HERE.parents[1]/m/"results" for m in ("mosaic", "mosaic2", "mosaic3")]
    paths.append(root/"upstream/mosaic/benchmarks/problems/navier_stokes_grid/references")
    blocked = tuple(str(path.resolve()) for path in paths)

    def guard(event, args):
        if event == "socket.connect" or event == "import" and args[0].startswith("cupy"):
            raise PermissionError("CPU-only offline verification")
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            location = os.path.abspath(os.fsdecode(args[0]))
            if any(location == d or location.startswith(d+os.sep) for d in blocked):
                raise PermissionError("unexpected archive")
    sys.addaudithook(guard)


@lru_cache(None)
def previous(name):
    if name+".py" not in BACKEND:
        raise ValueError(name)
    spec = importlib.util.spec_from_file_location("_mosaic2_audit_"+name, SECOND/(name+".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def reuse(fn, sizes=None, **bindings):
    """Rebuild one pinned function, with explicitly named protocol bindings.

    The previous verifier has literal cardinality assertions. Check that every requested
    dimension occurs exactly once. Neither the earlier verifier nor its globals change.
    """
    if Path(inspect.getfile(fn)).parent != SECOND or fn.__closure__:
        raise ValueError(fn)
    sizes = sizes or {}
    tree = ast.parse(inspect.getsource(fn))
    seen = Counter()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and type(node.value) is int and node.value in sizes:
            seen[node.value] += 1
            node.value = sizes[node.value]
    if seen != Counter(sizes.keys()):
        raise ValueError(("unexpected dimensions", fn.__name__, seen))
    names = {x.id for x in ast.walk(tree) if isinstance(x, ast.Name)}
    if set(bindings)-names:
        raise ValueError(("unexpected dependency", fn.__name__, set(bindings)-names))
    scope = {**fn.__globals__, **bindings}
    exec(compile(tree, f"{fn.__module__}.{fn.__name__}", "exec"), scope)
    return scope[fn.__name__]
