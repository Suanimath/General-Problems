"""Single CUDA runtime, with the same public cuFFT API and new shared library SONAME."""
from functools import lru_cache
import ctypes as ct
import sys
from rules import HERE
sys.path.insert(0,str(HERE.parent/"climate"/"cuda"))
import batch
from batch import cp


@lru_cache(1)
def cuda13_fft():
    if cp.cuda.runtime.runtimeGetVersion()//1000!=13:
        raise RuntimeError("use the same CUDA 13 environment as LI")
    lib=ct.CDLL("libcufft.so.12")
    p,i=ct.c_void_p,ct.c_int
    lib.cufftPlanMany.argtypes=[p,i,p,p,i,i,p,i,i,i,i]
    lib.cufftDestroy.argtypes=[i]
    lib.cufftSetStream.argtypes=[i,p]
    for fn in (lib.cufftExecZ2D,lib.cufftExecD2Z):
        fn.argtypes=[i,p,p]
    return lib


# Process-local injection. Do this before importing propagate, whose Lines
# takes a reference at import time. No solver code or arithmetic is replaced.
batch.fft_api=cuda13_fft
import propagate
from executor import Executor,compile_plan,after_recovery
from device_io import device_info,publish
from campaign import save_state,restore
if propagate.fft_api is not cuda13_fft:
    raise RuntimeError("mixed versions of the FFT library")
