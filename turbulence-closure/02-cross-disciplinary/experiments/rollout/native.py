"""Optional C acceleration of the same dealiased DNS, not used for LES."""
import ctypes as ct
import os
from pathlib import Path
import subprocess
import numpy as np

HERE = Path(__file__).resolve().parent
TMP = HERE/"tmp"
SRC = HERE/"native_dns.c"
SO = TMP/"native_dns.so"


def load():
    TMP.mkdir(exist_ok=True)
    if not SO.exists() or SO.stat().st_mtime_ns < SRC.stat().st_mtime_ns:
        obj = TMP/("native_dns_%d.so" % os.getpid())
        subprocess.run(["cc", "-std=c11", "-O3", "-march=native", "-ffp-contract=off",
                        "-Wall", "-Wextra", "-pipe", "-shared", "-fPIC", str(SRC),
                        "-o", str(obj), "-l:libfftw3.so.3"], check=True,
                       env=dict(os.environ, TMPDIR=str(TMP)))
        obj.replace(SO)
    dll = ct.CDLL(str(SO))
    p, f, i = ct.c_void_p, ct.c_double, ct.c_int
    dll.rollout_init.argtypes, dll.rollout_init.restype = (i, f, f, f, i), p
    dll.rollout_step.argtypes, dll.rollout_step.restype = (p,)*6, None
    dll.rollout_free.argtypes, dll.rollout_free.restype = (p,), None
    return dll


class Native:
    """Working buffers are recycled. Copy any needed snapshot before advancing."""
    def __init__(self, g, dt, measure=False):
        self.g = g
        self.dll = load()
        self.ctx = self.dll.rollout_init(g.n, dt, g.drag, g.nu, int(measure))
        if not self.ctx:
            raise MemoryError("FFTW planning failed")
        self.w = [np.zeros(g.shape, np.complex128) for _ in range(2)]
        self.nl = np.zeros_like(self.w[0])
        self.a = np.zeros_like(self.w[0])
        self.ix = 0

    def __del__(self):
        if getattr(self, "ctx", None):
            self.dll.rollout_free(self.ctx)

    def advance(self, w):
        if w.shape != self.g.shape or w.dtype != np.complex128 or not w.flags.c_contiguous:
            raise ValueError("complex contiguous Fourier array required")
        z = self.w[self.ix]
        if np.shares_memory(w, z):
            raise ValueError("solver input cannot alias destination")
        self.ix = 1-self.ix
        self.dll.rollout_step(self.ctx, w.ctypes.data, z.ctypes.data, self.nl.ctypes.data,
                              self.a.ctypes.data, self.g.force.ctypes.data)
        return z, self.nl, self.a, None
