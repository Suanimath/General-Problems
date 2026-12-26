"""Fixed 1024^2 DNS engine. One CUDA stream, no host transfer within an output interval."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import cupy as cp
import numpy as np

ROOT = Path(__file__).resolve().parent
N, M, DT = 1024, 1536, .000125
U, P, AREA = N*(N//2+1), M*(M//2+1), M*M
SHAPE = (N, N//2+1)
NEVER = 2**63-1
GROUP = 8
BLOCK = 256


def checked(status):
    if status:
        raise RuntimeError(f"cuFFT status {status}")


@lru_cache(1)
def fft_api():
    lib = ct.CDLL("libcufft.so.11")
    p, i = ct.c_void_p, ct.c_int
    lib.cufftPlanMany.argtypes = [p,i,p,p,i,i,p,i,i,i,i]
    lib.cufftSetStream.argtypes = [i,p]
    lib.cufftExecD2Z.argtypes = [i,p,p]
    lib.cufftExecZ2D.argtypes = [i,p,p]
    lib.cufftDestroy.argtypes = [i]
    lib.cufftGetSize.argtypes = [i,p]
    lib.cufftGetVersion.argtypes = [p]
    return lib


def fft_version():
    version = ct.c_int()
    checked(fft_api().cufftGetVersion(ct.byref(version)))
    return version.value


class Plan:
    """Out-of-place, contiguous and fixed on one non-default CUDA stream."""
    def __init__(self, stream, inverse):
        lib = fft_api()
        handle = ct.c_int(0)
        grid = (ct.c_int*2)(M,M)
        ni, no, kind, batch = (P,AREA,0x6c,4) if inverse else (AREA,P,0x6a,1)
        checked(lib.cufftPlanMany(ct.byref(handle),2,grid,None,1,ni,None,1,no,kind,batch))
        self.handle = handle.value
        checked(lib.cufftSetStream(self.handle,stream.ptr))
        self.compute = lib.cufftExecZ2D if inverse else lib.cufftExecD2Z
        buf = ct.c_size_t()
        checked(lib.cufftGetSize(self.handle,ct.byref(buf)))
        self.work_bytes = buf.value

    def __call__(self, src, dst):
        checked(self.compute(self.handle,src.data.ptr,dst.data.ptr))

    def close(self):
        if self.handle:
            checked(fft_api().cufftDestroy(self.handle))
            self.handle = 0


@lru_cache(1)
def kernels():
    module = cp.RawModule(code=(ROOT/"dns.cu").read_text(),options=("-std=c++17","--fmad=false"))
    return tuple(module.get_function(name) for name in ("lift","product","take_step"))


def empty_monitor():
    return np.array([0, NEVER, 0],dtype=np.uint64)


def peak(monitor):
    return float(np.sqrt(monitor[2:3].view(np.float64)[0]))


class Engine:
    """Even graph width returns the current field and newest A(w) to buffer 0."""
    def __init__(self):
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.lift,self.product,self.step = kernels()
        self.start, self.stop = cp.cuda.Event(), cp.cuda.Event()
        with self.stream:
            self.inv, self.fwd = Plan(self.stream,True), Plan(self.stream,False)
            self.w = [cp.zeros(SHAPE,dtype=cp.complex128) for _ in range(2)]
            self.hist = [cp.zeros_like(self.w[0]) for _ in range(2)]
            self.monitor = cp.asarray(empty_monitor())
            self.spec = cp.empty((4,P),dtype=cp.complex128)
            self.real = cp.empty((4,AREA),dtype=cp.float64)
            iy = np.arange(N,dtype=np.float64)
            iy[N//2:] -= N
            q = iy[:,None]**2+np.arange(N//2+1,dtype=np.float64)[None,:]**2
            self.iq = cp.asarray(np.divide(1.,q,out=np.zeros_like(q),where=q>0))
            self._single(0)
            self._single(1)
            self.stream.synchronize()
            self.stream.begin_capture()
            for j in range(GROUP):
                self._single(j%2)
            self.graph = self.stream.end_capture()
            self.graph.launch(self.stream)
            self.stream.synchronize()
        self.memory = dict(
            fixed_arrays=sum(a.nbytes for a in [*self.w,*self.hist,self.spec,self.real,self.monitor,self.iq]),
            cufft_work=self.inv.work_bytes+self.fwd.work_bytes,
            cupy_pool_reserved=cp.get_default_memory_pool().total_bytes())

    def _single(self,j):
        other = 1-j
        self.lift(((P+BLOCK-1)//BLOCK,), (BLOCK,), (self.w[j], self.iq, self.spec),stream=self.stream)
        self.inv(self.spec,self.real)
        self.product(((AREA//2+BLOCK-1)//BLOCK,), (BLOCK,), (self.real,self.monitor),stream=self.stream)
        self.fwd(self.real,self.spec)
        self.step(((U+BLOCK-1)//BLOCK,), (BLOCK,),
                  (self.w[j],self.hist[j],self.spec,self.w[other],self.hist[other],self.monitor),
                  stream=self.stream)

    def load(self, state, history=None, monitor=None):
        if monitor is None:
            monitor = empty_monitor()
            monitor[2] = np.asarray(np.max(np.abs(state))**2,dtype=np.float64).view(np.uint64)
        if state.shape!=SHAPE or state.dtype!=np.complex128 or int(monitor[0])%GROUP:
            raise ValueError("invalid DNS state or graph phase")
        if history is None and monitor[0]:
            raise ValueError("missing AB2 history")
        with self.stream:
            self.w[0].set(np.ascontiguousarray(state),stream=self.stream)
            self.w[1].fill(0)
            if history is None:
                self.hist[0].fill(0)
            else:
                self.hist[0].set(np.ascontiguousarray(history),stream=self.stream)
            self.hist[1].fill(0)
            self.monitor.set(monitor,stream=self.stream)
            self.stream.synchronize()

    def advance(self, count):
        if count <= 0 or count%GROUP:
            raise ValueError("advance an integral number of CUDA graphs")
        with self.stream:
            t0 = perf_counter()
            self.start.record(self.stream)
            for _ in range(count//GROUP):
                self.graph.launch(self.stream)
            self.stop.record(self.stream)
            self.stop.synchronize()
            wall = perf_counter()-t0
            seconds = cp.cuda.get_elapsed_time(self.start,self.stop)*1e-3
            monitor = self.monitor.get(stream=self.stream)
        return monitor,seconds,wall

    def snapshots(self, diagnostic=False):
        # Current W[n], A[n-1]; for diagnostics only, W[n-1], A[n-2].
        requested = [self.w[0],self.hist[0]]
        if diagnostic:
            requested.extend((self.w[1],self.hist[1]))
        with self.stream:
            return [v.get(stream=self.stream) for v in requested]

    def close(self):
        self.stream.synchronize()
        self.graph = None
        self.inv.close()
        self.fwd.close()
