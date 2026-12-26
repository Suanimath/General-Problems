"""One reusable CPU plan per closure. See speed.cpp. Not reentrant."""
import ctypes as ct
import numpy as np

class Compiled:
    def __init__(self, path, n, order=-1, *, width=1.0625, pad=1.5625, power=1.5,
                 threshold=1/16, gain=1., covariance=.35, guard=True,
                 exponent=4, radius2=4., project=False, measure=False):
        """order=0 is the deconvolved low-low term, order>0 is NGM2*order."""
        lib=ct.CDLL(str(path))
        i=ct.c_int
        f=ct.c_double
        p=ct.c_void_p
        lib.create.argtypes=[i,i,i,i,i,i,f,f,f,f,f,i,f]
        lib.create.restype=p
        lib.run.argtypes=[p,p,p]
        lib.run.restype=None
        lib.destroy.argtypes=[p]
        lib.destroy.restype=None
        self._lib=lib
        if order>=0:
            pad=1.5
            covariance=0.
            guard=False
            width=1.
        if order==-4:
            guard=False
        if order==-3:
            guard=False
            width=1.
        if order==-2 and power!=1.5:
            raise ValueError("adaptive covariance assumes power 1.5")
        m=int(n*pad)
        if (m<width*n or (project and m<1.5*n) or
            n%2 or m%2 or exponent<=0 or threshold<=0 or radius2<=2):
            raise ValueError("invalid grid or model parameters")
        self._ptr=lib.create(n,m,order,project,measure,exponent,width,power,threshold,
                             gain,covariance,guard,radius2)
        if self._ptr is None:
            raise RuntimeError("FFTW initialization failed")
        self.out=np.empty((5,n,n),np.float64)
        self.shape=(n,n//2+1)
        self._out=self.out.ctypes.data

    def __call__(self,w):
        if w.shape!=self.shape or w.dtype!=np.complex128 or not w.flags.c_contiguous:
            raise ValueError("need contiguous normalized complex128 rfft2")
        if self._ptr is None:
            raise RuntimeError("plan closed")
        self._lib.run(self._ptr,w.ctypes.data,self._out)
        return self.out  # overwritten on the next invocation

    def close(self):
        if getattr(self,'_ptr',None):
            self._lib.destroy(self._ptr)
            self._ptr=None

    def __del__(self):
        self.close()
