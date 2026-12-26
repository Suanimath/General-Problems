"""CPU harness for the production elementwise equations, without a CUDA import.

Replace block reductions by one serial lane, use SciPy FFTs, and evaluate the
pruned two-dimensional spectra by direct sums of cube roots. The global CUDA
scheduler, reductions' association order and cuFFT are outside this test.
"""
import ast
import ctypes as ct
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy import fft

HERE = Path(__file__).resolve().parents[1]
CUDA = HERE.parent / "climate" / "cuda"
sys.path.insert(0, str(HERE))
import law
from law import MULTISTEP, grid

I, D, Z = np.int32, np.float64, np.complex128


def extract(path, names, owner=None, scope=None):
    """Load named numerical definitions only. Skip imports, initialization and mains."""
    tree = ast.parse(path.read_text())
    outer = tree if owner is None else next(n for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == owner)
    tree.body = [n for n in outer.body if
        (isinstance(n, ast.FunctionDef) and n.name in names) or
        (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name)
                                           and t.id in names for t in n.targets))]
    result = {}
    exec(compile(tree, str(path), "exec"), globals() if scope is None else scope, result)
    if set(result) != set(names):
        raise RuntimeError(f"Changed source definitions in {path}")
    return result


globals().update(extract(CUDA / "batch.py", ["maps", "features", "tables", "ABSCISSA", "COEFF"]))
globals().update(extract(HERE / "propagate.py", ["source"]))


def compile_host(scheme):
    """Compile only expressions on the paths used by Four, as portable C++17."""
    code = source(scheme)

    def drop(begin, end, replacement=""):
        nonlocal code
        lo = code.index(begin)
        hi = code.index(end, lo)
        code = code[:lo] + replacement + "\n" + code[hi:]

    drop("// 256 threads per block", 'extern "C" __global__ void begin_state',
         "template<int L,bool MaxLast=false> inline void sum_block(double (&)[L]){}")
    drop("// Compute one pair of global", 'extern "C" __global__ void tuned_jh')
    drop("// The dealiased bracket M", "constexpr double B0")
    drop("// Only the rows / columns", 'extern "C" __global__ void line_prep')
    code = code.replace("__device__", "").replace("__shared__", "")
    code = code.replace("j+=256", "j++").replace("__syncthreads();", "")
    code = """
    #include <cmath>
    #include <algorithm>
    using namespace std;
    struct double2 { double x,y; };
    struct dim { int x; };
    dim blockIdx={0},blockDim={1},threadIdx={0};
    """ + code
    types = {}
    wrappers = []
    for name, signature in re.findall(r'extern "C" __global__ void (\w+)\(([^)]*)\)', code):
        args = signature.split(",")
        names = [re.split(r"[\s*]+", v.strip())[-1] for v in args]
        types[name] = [ct.c_int] + [ct.c_void_p if "*" in v else
                                    ct.c_int if "int" in v else ct.c_double for v in args]
        wrappers.append(f'extern "C" void cpu_{name}(int count,{signature})'
                        f'{{for(int id=0;id<count;++id){{blockIdx.x=id;'
                        f'{name}({",".join(names)});}}}}')
    code = code.replace("__global__", "") + "\n" + "\n".join(wrappers)
    with TemporaryDirectory(prefix="transport-cpu-") as folder:
        cpp = Path(folder) / "host.cpp"
        so = cpp.with_suffix(".so")
        cpp.write_text(code)
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2",
                        "-fPIC", "-shared", str(cpp), "-o", str(so)], check=True)
        library = ct.CDLL(str(so))

    def run(name, count, *args):
        fn = getattr(library, "cpu_" + name)
        fn.argtypes, fn.restype = types[name], None
        values = []
        for arg, kind in zip(args, fn.argtypes[1:], strict=True):
            if kind == ct.c_void_p:
                if not arg.flags.c_contiguous:
                    raise ValueError("Noncontiguous device-equivalent array")
                values.append(arg.ctypes.data)
            else:
                values.append(arg)
        fn(count, *values)

    return run


class Host:
    """Preserve the step dispatcher, substitute host buffers and host FFTs."""

    def __init__(self, compiled, src, n, settings, batch):
        self.host = compiled["if4" if settings.scheme == "rk4" else settings.scheme]
        self.stream = None
        self.preset = settings
        self.k, self.n, self.batch = settings.k, n, batch
        self.model = settings.base()
        self.code = code = dict(line=-3, fast=-3, visible=0, jh=5, ngm4=2, ngm6=3)[self.model]
        self.ring = code == -3
        self.dt = law.DT[src] / self.k
        self.m = m = 25*n//16 if settings.method == "ring" else 3*n//2
        self.u, self.p, self.r = n*(n//2+1), m*(m//2+1), m*m
        self.info = tables(n, code, 2., law.NU[src], law.AXIS[src], self.dt)[0]
        self.idx, self.offset, self.op = maps(n, m)
        self.f = features(n, m, code, 2.)
        self.nf = len(self.f)
        self.obs = np.zeros((batch, 24))
        self.w = np.empty((batch, n, n//2+1), complex)
        self.acc, self.phase, self.probe, self.tmp = [np.zeros_like(self.w) for _ in range(4)]
        self.lift = np.empty((batch, self.nf, m, m//2+1), complex)
        self.real = np.empty((batch, self.nf, m, m))
        self.physical = np.empty((batch, m, m))
        self.out = np.empty((batch, m, m//2+1), complex)
        self.vector = np.empty((batch, 2, m, m))
        self.gate = np.empty((batch, 2, m, m//2+1), complex)
        self.weighted = np.empty_like(self.vector)
        op, self.co = law.table(src, n, settings)
        self.fade, self.load = op.fade, op.load
        if settings.mapping == "symmetric":
            valid = self.idx >= 0
            self.f[:, valid] *= op.sigma.ravel()[self.idx[valid]]
        self.stress = np.zeros((3, *self.w.shape), complex)
        self.lines = np.zeros((batch, 4, m), complex)
        self.vertical = self.totals = None
        self.kernels = dict(thirds=self.thirds)
        self.calls = self.refreshes = 0
        self.history = []
        self.filt = 1. if code in (2, 3) else self.info[2]

    def begin(self, x):
        self.launch("begin_state", self.batch*256, self.code, self.u, self.info,
                    x, self.w, self.acc, self.obs)

    def launch(self, name, threads, *args):
        if name == "rows":
            return  # already computed in thirds
        reduced = {"clock_finish", "clock_begin", "begin_state", "analyze", "gate_weight", "tuned_jh"}
        self.host(name, threads//256 if name in reduced else threads, *args)
        if name == "clock_finish":
            self.history.append((self.w*self.filt).copy())

    def thirds(self, blocks, lanes, args, stream):
        field = self.vector
        eps = self.obs[:, 14, None, None]
        weight = np.divide(eps, eps+(field*field).sum(axis=1),
                           out=np.zeros_like(field[:, 0]), where=eps>0)
        denom = (weight*weight).sum(axis=(1, 2))
        self.obs[:, 16] = np.divide(1.5*self.obs[:, 13], denom,
                                    out=np.zeros_like(denom), where=denom>0)
        h = weight[:, None]*field
        roots = np.exp(-2j*np.pi*(np.arange(self.m) % 3)/3)
        self.lines[:, :2] = (h*roots).sum(axis=-1)
        self.lines[:, 2:] = (h*roots[:, None]).sum(axis=-2)

    def line_transform(self, lines):
        lines[:] = fft.fft(lines, axis=-1, workers=1)

    def inv2(self, spectral, physical):
        self.refreshes += 1
        physical[:] = fft.irfft2(spectral, norm="forward", workers=1)

    def back(self, spectral, physical):
        self.calls += 1
        physical[:] = fft.irfft2(spectral, norm="forward", workers=1)

    def forward(self, physical, spectral):
        spectral[:] = fft.rfft2(physical, workers=1)

    fwd2 = forward

    def segment(self, frames=1):
        self.boot()
        for _ in range(frames*self.k//4 - 1):
            self.regular()
        return np.stack(self.history)


for _name, _func in extract(HERE / "propagate.py", ["bracket", "advance", "boot", "regular"],
                           "Four").items():
    setattr(Host, _name, _func)

