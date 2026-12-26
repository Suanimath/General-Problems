"""Read only whitelisted, byte-verified Mosaic Python sources. No package import."""

from __future__ import annotations

import __future__
import ast
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

PIN = "230ee5cfab3c6bf5db17f974bab07ad8c7c2c46d"
PROBLEM = "mosaic/benchmarks/problems/navier_stokes_grid"
CORE = "mosaic/benchmarks/core"
SOLVERS = "mosaic/tesseracts/navier-stokes-grid"
CHECKSUMS = {
    f"{PROBLEM}/kolmogorov.py": "3aae03d8982091efc35b487ca09b18e6dad6ffe847c37101736cba33439d7777",
    f"{PROBLEM}/physics.py": "82c77724da7abce40c78bc10f9e07e7ecc6c45acd0feeeae37057715a07e8cba",
    f"{PROBLEM}/config.py": "e4d47eca057e17519c4944909dbb9eba55c5f3e0f709402a7e79a3b92bb11a7a",
    f"{PROBLEM}/cylinder.py": "d04843263159d0e2066f1fe073f8a6467771491719646a0aea798590bb0ba711",
    f"{CORE}/utils.py": "221dad15409ff10409d8ee88c38236b9633972eb4b077ae38496606d3372122b",
    f"{CORE}/runner.py": "32c60a2696bbe7f7a9f7a79c5dd0dcb56c0801d7c93a62c0cdb829417076a4ba",
    f"{SOLVERS}/exponax/tesseract_api.py": "42f121014110a74fb75e00c16710bb6ab125ca0a5e95106a0540bc3a2e88d567",
    f"{SOLVERS}/jax-cfd/tesseract_api.py": "b950a93673701766dfbc6191681e090c916c3304a280ef9cc5a5504f6934d13c",
    "docs/scripts/scoreboard.py": "85ddda2f2c7a4b6068b16099e6052fabdf04365dc68b82780b3f343f9140d32d",
}


class Source:
    """Preserve bodies, decorators, defaults and line numbers. Defer schema hints."""

    def __init__(self, root: Path, name: str):
        self.filename = str(root / name)
        data = (root / name).read_bytes()
        actual = sha256(data).hexdigest()
        if actual != CHECKSUMS[name]:
            raise ValueError(f"Wrong Mosaic source {name} (expected ref {PIN}, got sha256 {actual})")
        self.nodes = ast.parse(data, self.filename).body

    def definitions(self, names: str, **external):
        wanted = set(names.split())
        nodes = []
        for node in self.nodes:
            if isinstance(node, ast.FunctionDef):
                name = node.name
            elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
            else:
                continue
            if name in wanted:
                nodes.append(node)
                wanted.remove(name)
        if wanted:
            raise ValueError(f"Missing in {self.filename}: {sorted(wanted)}")
        module = ast.Module(nodes, type_ignores=[])
        code = compile(module, self.filename, "exec", __future__.annotations.compiler_flag,
                       dont_inherit=True)
        scope = {"__name__": "mosaic_pinned", **external}
        exec(code, scope)
        return SimpleNamespace(**scope)

    def _expr(self, expr, **scope):
        return eval(compile(ast.Expression(expr), self.filename, "eval"), scope)

    def config(self, kolmogorov, jnp):
        """Extract experiment physics and checks, plus the jax_cfd overrides."""
        override, physics, gates = None, {}, None
        for node in self.nodes:
            if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == (
                "_SOLVERS['jax_cfd'].input_overrides"
            ):
                override = self._expr(node.value, jnp=jnp)
            if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)):
                continue
            call = node.value
            if ast.unparse(call.func) != "problem.add_experiment" or not call.args:
                continue
            experiment = ast.literal_eval(call.args[0])
            if experiment in ("forward/kolmogorov", "forward/kolmogorov_laminar"):
                fields = {kw.arg: kw.value for kw in call.keywords}
                physics[experiment] = self._expr(fields["physics"], kolmogorov=kolmogorov)
                if experiment == "forward/kolmogorov":
                    gates = self._expr(fields["status_check"], kolmogorov=kolmogorov)
        if override is None or len(physics) != 2 or not gates:
            raise ValueError("Incomplete Mosaic configuration")
        return physics, override, gates

    def defaults(self, np):
        """The additional numerical Field defaults from each InputSchema."""
        schema = next(n for n in self.nodes if isinstance(n, ast.ClassDef) and n.name == "InputSchema")
        out = {}
        for node in schema.body:
            if not isinstance(node, ast.AnnAssign):
                continue
            fields = {kw.arg: kw.value for kw in node.value.keywords}
            if "default_factory" in fields:
                value = self._expr(fields["default_factory"], np=np)()
            else:
                value = ast.literal_eval(fields["default"])
            out[node.target.id] = value
        return out


def load_verified(upstream):
    root = Path(upstream).resolve(strict=True)
    return {name: Source(root, name) for name in CHECKSUMS}
