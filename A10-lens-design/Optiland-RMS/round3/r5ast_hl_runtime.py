"""Minimal audited source loader for the CPU-only HyperLens replay.

No import of the full third-party packages, checkpoints or model weights.
Each source comes from a verified published git blob. Unrelated plotting, I/O,
training and dispatch routines are omitted, not patched in the source tree.
"""

import ast
import hashlib
import os
import subprocess
import sys
import types
from pathlib import Path
import numpy as np
import yaml
from r5ast_hl_audit import ROOT, DLROOT, REV, DLREV, CONFIG


def torch_cpu():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    assert os.environ["OMP_NUM_THREADS"] == os.environ["MKL_NUM_THREADS"] == "1"
    extra = os.environ.get(
        "HL_TORCH", str(Path.home() / "aerospace-rl-venv/lib/python3.12/site-packages")
    )
    if Path(extra).is_dir() and extra not in sys.path:
        sys.path.append(extra)
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_initialized()
    torch.random.default_generator.manual_seed(42)
    return torch


class Review:
    """Read only tracked original files. Do not import package initializers."""

    def __init__(self, root, rev):
        self.root = root
        self.hashes = {}
        self.used = {}
        raw = subprocess.check_output(
            ["git", "-C", str(root), "ls-tree", "-r", rev],
            env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_OPTIONAL_LOCKS": "0"},
        ).decode()
        for line in raw.splitlines():
            meta, path = line.split("\t", 1)
            mode, kind, sha = meta.split()
            if mode in {"100644", "100755"} and kind == "blob":
                self.hashes[path] = sha

    def snapshot(self, path):
        name = self.root / path
        assert name.resolve() == name and name.is_file()
        contents = name.read_bytes()
        oid = hashlib.sha1(f"blob {len(contents)}\0".encode() + contents).hexdigest()
        if oid != self.hashes[path]:
            raise ValueError("Snapshot mismatch for " + path)
        self.used[path] = oid
        return contents

    def source(self, path):
        return self.snapshot(path).decode()

    def fresh(self, name, package=False):
        if name in sys.modules:
            raise ImportError("Package already loaded: " + name)
        parent, _, key = name.rpartition(".")
        module = types.ModuleType(name)
        module.__package__ = name if package else parent
        if package:
            module.__path__ = []  # Only the explicitly loaded, pinned sources can be imported.
        sys.modules[name] = module
        if parent:
            setattr(sys.modules[parent], key, module)
        return module

    def module(self, name):
        path = name.replace(".", "/") + ".py"
        text = self.source(path)
        m = self.fresh(name)
        m.__file__ = str(self.root / path)
        exec(compile(text, m.__file__, "exec", dont_inherit=True), vars(m))
        return m

    def extract(self, path, names, env, owner=None):
        """Execute a reviewed list of functions unchanged, with type-only names postponed."""
        src = self.source(path)
        nodes = ast.parse(src).body
        if owner:
            nodes = next(x.body for x in nodes if isinstance(x, ast.ClassDef) and x.name == owner)
        body = [x for x in nodes if isinstance(x, ast.FunctionDef) and x.name in names]
        assert {x.name for x in body} == set(names)
        code = ast.Module(body=body, type_ignores=[])
        import __future__

        scope = dict(env)
        exec(
            compile(
                code,
                str(self.root / path),
                "exec",
                flags=__future__.annotations.compiler_flag,
                dont_inherit=True,
            ),
            scope,
        )
        return {k: scope[k] for k in names}


def prepare_lens(dl, geom, torch):
    root = dl.fresh("deeplens", True)
    opt = dl.fresh("deeplens.optics", True)
    prefix = "deeplens.optics."
    dl.fresh(prefix + "light", True)
    shapes = dl.fresh(prefix + "geometric_surface", True)
    materials = dl.fresh(prefix + "material", True)
    dl.module(prefix + "base")
    config = dl.module(prefix + "config")
    for name in ("CDGM.AGF", "SCHOTT.AGF", "MISC.AGF", "PLASTIC2022.AGF", "materials_data.json"):
        dl.snapshot("deeplens/optics/material/" + name)
    materials.Material = dl.module(prefix + "material.materials").Material
    ray = dl.module(prefix + "light.ray").Ray
    dl.module(prefix + "geometric_surface.base")
    shapes.Plane = dl.module(prefix + "geometric_surface.plane").Plane
    shapes.Aperture = dl.module(prefix + "geometric_surface.aperture").Aperture
    shapes.Spheric = dl.module(prefix + "geometric_surface.spheric").Spheric
    config_constants = {k: v for k, v in vars(config).items() if k.isupper()}
    selected = (
        "trace",
        "trace2sensor",
        "forward_tracing",
        "backward_tracing",
        "calc_entrance_pupil",
        "compute_intersection_points_2d",
    )
    functions = dl.extract(
        "deeplens/optics/geolens.py",
        selected,
        dict(
            torch=torch,
            np=np,
            Ray=ray,
            Material=materials.Material,
            Aperture=shapes.Aperture,
            **config_constants,
        ),
        owner="GeoLens",
    )

    class AxialShape:
        # The April DeepLens release stacks d, pos_x and pos_y as 0-D tensors.
        # HyperLens _build_lens supplies d with shape (1,). A view is sufficient
        # and preserves the original gradient, dtype and device.
        def __setattr__(self, name, value):
            if name == "d" and torch.is_tensor(value) and value.shape == (1,):
                value = value.reshape(())
            super().__setattr__(name, value)

    class Spheric(AxialShape, shapes.Spheric):
        pass

    class Aperture(AxialShape, shapes.Aperture):
        pass

    class Base:
        def __init__(self, filename, device):
            assert device == "cpu"
            torch.set_default_dtype(torch.float32)
            self.device = device
            self.aper_idx = 6
            self.r_sensor = float(geom["r_sensor_mm"])
            self.sensor_size = (np.sqrt(2.0) * self.r_sensor,) * 2
            self.foclen = float(geom["foclen_mm"])
            self.d_sensor = torch.tensor(float(geom["d_sensor_mm"]), device=device)
            self.surfaces = []
            for i, s in enumerate(geom["surfaces"]):
                assert s["i"] == i
                kw = dict(device=device, r=float(s["r"]), d=float(s["d"]))
                if s["is_stop"]:
                    assert i == self.aper_idx and s["type"] == "Aperture"
                    face = Aperture(**kw)
                else:
                    assert s["type"] == "Spheric"
                    face = Spheric(c=float(s["c"]), mat2=s["mat2_name"], **kw)
                self.surfaces.append(face)

        def calc_pupil(self):
            # Only template bookkeeping calls this stub. Every scored ray recomputes
            # the paraxial entrance pupil with the original method from the live lens.
            self.entr_pupilz, self.entr_pupilr = self.calc_entrance_pupil(paraxial=True)

    root.GeoLens = opt.GeoLens = type("GeoLens", (Base,), functions)
    return root.GeoLens, materials.Material


def prepare_program(geom):
    torch = torch_cpu()
    dl, hl = Review(DLROOT, DLREV), Review(ROOT, REV)
    GeoLens, Material = prepare_lens(dl, geom, torch)
    for p in (
        "optical_rl",
        "optical_rl.qd",
        "optical_rl.qd.lensmega",
        "optical_rl.qd.lensmega.problem",
        "optical_rl.qd.lensmega.descriptors",
    ):
        hl.fresh(p, True)
    m = {}
    for name in (
        "problem.base",
        "problem.lens_template",
        "descriptors.base",
        "descriptors.seidel",
        "problem.tracing",
        "problem.paraxial",
        "problem.penalties",
        "problem.lens_problem",
        "problem.full_dof",
    ):
        m[name] = hl.module("optical_rl.qd.lensmega." + name)
    cfg = yaml.safe_load(hl.source(str(CONFIG.relative_to(ROOT))))
    params = cfg["problem"].copy()
    assert params.pop("kind") == "lens"
    options = m["problem.lens_problem"].LensProblemConfig(**params, device="cpu")
    seidel = m["descriptors.seidel"].SeidelDescriptor(seidel_terms=cfg["descriptor"]["params"]["terms"])
    prob = m["problem.full_dof"].FullDOFLensProblem(options, seidel)
    prob._ensure_backend()
    assert prob.theta_dim == 37 and prob.template.element_groups == (
        (0, 1),
        (2, 3),
        (4, 5),
        (7, 8),
        (9, 10),
        (11, 12),
    )
    return types.SimpleNamespace(
        prob=prob, cfg=cfg, hl=hl, dl=dl, torch=torch, m=m, GeoLens=GeoLens, Material=Material
    )
