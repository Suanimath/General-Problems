"""Graph-captured classical RK4. No AB2 history or implicit terms."""
from functools import lru_cache
from pathlib import Path
import sys
from time import perf_counter

import cupy as cp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from engine import Plan, kernels, N, M, U, P, AREA, BLOCK, SHAPE, NEVER, empty_monitor, peak

GROUP = 4
DT = .0005


@lru_cache(1)
def stage():
    module = cp.RawModule(code=(HERE/"rk.cu").read_text(),options=("-std=c++17","--fmad=false"))
    return module.get_function("stage")


class RK:
    """The final graph in an output interval logs its last step's stage means."""
    def __init__(self,dt):
        if dt not in (DT,DT/2):
            raise ValueError("unrecognized step length")
        self.dt = np.float64(dt)
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.lift,self.product,_ = kernels()
        self.step = stage()
        self.start, self.stop = cp.cuda.Event(), cp.cuda.Event()
        with self.stream:
            self.inv, self.fwd = Plan(self.stream,True), Plan(self.stream,False)
            self.w = cp.zeros(SHAPE,dtype=cp.complex128)
            self.y, self.acc = cp.empty_like(self.w),cp.empty_like(self.w)
            self.log = cp.empty((4,*SHAPE),dtype=cp.complex128)
            self.monitor = cp.asarray(empty_monitor())
            self.spec = cp.empty((4,P),dtype=cp.complex128)
            self.real = cp.empty((4,AREA),dtype=cp.float64)
            iy = np.arange(N,dtype=np.float64)
            iy[N//2:] -= N
            q = iy[:,None]**2+np.arange(N//2+1,dtype=np.float64)[None,:]**2
            self.iq = cp.asarray(np.divide(1.,q,out=np.zeros_like(q),where=q>0))
            self._single(True)
            self.stream.synchronize()
            self.graphs = []
            for log in (False,True):
                self.stream.begin_capture()
                for j in range(GROUP):
                    self._single(log and j==GROUP-1)
                g = self.stream.end_capture()
                self.graphs.append(g)
                g.launch(self.stream)
                self.stream.synchronize()
        self.memory = dict(
            fixed_arrays=sum(a.nbytes for a in [self.w,self.y,self.acc,self.log,self.spec,
                                                self.real,self.monitor,self.iq]),
            cufft_work=self.inv.work_bytes+self.fwd.work_bytes,
            cupy_pool_reserved=cp.get_default_memory_pool().total_bytes())

    def _single(self,log):
        for s in range(4):
            src = self.y if s else self.w
            self.lift(((P+BLOCK-1)//BLOCK,), (BLOCK,), (src,self.iq,self.spec),stream=self.stream)
            self.inv(self.spec,self.real)
            self.product(((AREA//2+BLOCK-1)//BLOCK,), (BLOCK,), (self.real,self.monitor),stream=self.stream)
            self.fwd(self.real,self.spec)
            self.step(((U+BLOCK-1)//BLOCK,), (BLOCK,),
                      (self.w,self.y,self.acc,self.spec,self.log,self.monitor,
                       self.dt,np.int32(s),np.int32(log)),stream=self.stream)

    def load(self,state,monitor=None):
        if monitor is None:
            monitor = empty_monitor()
            monitor[2] = np.float64(np.max(np.abs(state))**2).view(np.uint64)
        if (state.shape!=SHAPE or state.dtype!=np.complex128 or int(monitor[0])%(4*GROUP)
                or monitor.dtype!=np.uint64 or monitor[1]!=NEVER):
            raise ValueError("invalid initial or resumed RK state")
        with self.stream:
            self.w.set(np.ascontiguousarray(state),stream=self.stream)
            self.monitor.set(monitor,stream=self.stream)
            self.stream.synchronize()
        return monitor

    def advance(self,count):
        if count<=0 or count%GROUP:
            raise ValueError("advance an integer number of graphs")
        with self.stream:
            t0 = perf_counter()
            self.start.record(self.stream)
            for _ in range(count//GROUP-1):
                self.graphs[0].launch(self.stream)
            self.graphs[1].launch(self.stream)
            self.stop.record(self.stream)
            self.stop.synchronize()
            wall = perf_counter()-t0
            seconds = cp.cuda.get_elapsed_time(self.start,self.stop)*1e-3
            monitor = self.monitor.get(stream=self.stream)
        return monitor,seconds,wall

    def snapshots(self):
        with self.stream:
            return self.w.get(stream=self.stream),self.log.get(stream=self.stream)

    def close(self):
        self.stream.synchronize()
        self.graphs.clear()
        self.inv.close()
        self.fwd.close()
