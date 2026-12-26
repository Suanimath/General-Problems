"""Optional single-thread FFTW adapter using only the host's libfftw3."""
import ctypes as ct
from ctypes.util import find_library
import numpy as np

P, I = ct.c_void_p, ct.c_int
ESTIMATE = 64


def aligned(shape, dtype):
    dt = np.dtype(dtype)
    n = int(np.prod(shape))
    base = np.empty(n*dt.itemsize+63, dtype=np.uint8)
    offset = (-base.ctypes.data) % 64
    return base[offset:offset+n*dt.itemsize].view(dt).reshape(shape)


def library():
    filename = find_library("fftw3")
    if not filename:
        raise RuntimeError("use the scipy backend when libfftw3 is unavailable")
    lib = ct.CDLL(filename)
    for name in ("c2r", "r2c"):
        fun = getattr(lib, f"fftw_plan_dft_{name}_2d")
        fun.argtypes, fun.restype = (I, I, P, P, ct.c_uint), P
        run = getattr(lib, f"fftw_execute_dft_{name}")
        run.argtypes, run.restype = (P, P, P), None
    lib.fftw_destroy_plan.argtypes, lib.fftw_destroy_plan.restype = (P,), None
    return lib


class RealFFTs:
    def __init__(self, size, fields):
        self.lib = library()
        self.spec = aligned((size, size//2+1), complex)
        self.real = aligned((fields, size, size), float)
        self.x = aligned((size, size), float)
        assert self.real.strides[0]%64 == 0
        self.cbuf = self.spec.ctypes.data
        self.rbuf = self.x.ctypes.data
        self.c2r = self.lib.fftw_plan_dft_c2r_2d(size, size, self.cbuf, self.rbuf, ESTIMATE)
        self.r2c = self.lib.fftw_plan_dft_r2c_2d(size, size, self.rbuf, self.cbuf, ESTIMATE)
        self.scale = 1/(size*size)
        if not self.c2r or not self.r2c:
            raise MemoryError("FFTW plan creation failed")

    def __del__(self):
        for attr in ("c2r", "r2c"):
            if plan := getattr(self, attr, None):
                self.lib.fftw_destroy_plan(plan)

    def derivatives(self, mult, w):
        m = len(w)//2
        for op, out in zip(mult, self.real):
            self.spec.fill(0)
            for row in (slice(None, m), slice(1-m, None)):
                np.multiply(op[row, :m], w[row, :m], out=self.spec[row, :m])
            self.lib.fftw_execute_dft_c2r(self.c2r, self.cbuf, out.ctypes.data)
        return self.real

    def forward(self, v, n):
        self.x[:] = v
        self.lib.fftw_execute_dft_r2c(self.r2c, self.rbuf, self.cbuf)
        result = np.zeros((n, n//2+1), dtype=complex)
        m = n//2
        for row in (slice(None, m), slice(1-m, None)):
            np.multiply(self.spec[row, :m], self.scale, out=result[row, :m])
        return result
