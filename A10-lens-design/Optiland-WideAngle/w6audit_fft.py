"""Minimal explicit Z2Z cuFFT dispatch. Only CUDA kernels manipulate samples."""
import ctypes as c
from o6host import cp, pulse


class FFTCheck:
    def __init__(self, engine, n):
        self.engine = engine
        self.size,self.grid = {256:(1024,(8192,)), 512:(2048,(32768,))}[n]
        self.data = cp.empty((self.size,self.size),dtype=cp.complex128)
        self.out = cp.empty(216,dtype=cp.float64)
        self.delta = cp.empty(6,dtype=cp.float64)
        self.z = c.CDLL('libcufft.so.11')
        self.plan = c.c_int()
        self.exec('cufftPlan2d',c.byref(self.plan),self.size,self.size,0x69)
        self.exec('cufftSetStream',self.plan,c.c_void_p(cp.cuda.get_current_stream().ptr))

    def exec(self,name,*args):
        code=getattr(self.z,name)(*args)
        if code:
            raise RuntimeError(f'{name} returned cuFFT status {code}')

    def sample(self, k, q):
        p=c.c_void_p(self.data.data.ptr)
        self.engine.call('fill_padded',self.grid,self.engine.image,self.data,self.size)
        self.exec('cufftExecZ2Z',self.plan,p,p,-1)
        self.engine.call('psf',self.grid,self.data)
        self.exec('cufftExecZ2Z',self.plan,p,p,-1)
        self.engine.call('sample_fft',(1,),self.engine.store,self.data,q,self.out,k,self.size)

    def finish(self, q):
        self.engine.call('score',(1,),self.engine.store,self.out)
        self.engine.call('check_fft',(1,),self.engine.store,q,self.out,self.delta)
        pulse()
        self.exec('cufftDestroy',self.plan)
        return self.delta
