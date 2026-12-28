"""Compile GPU code offline under the same host resource guard."""
from cupy_backends.cuda.libs import nvrtc
from importlib import import_module
from hashlib import sha256
import sys


def run(module,fn='source'):
    src=getattr(import_module(module),fn)().encode()
    h=nvrtc.createProgram(src.decode(),'verify.cu',(),())
    opts=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true','--gpu-architecture=compute_120')
    try:
        nvrtc.compileProgram(h,opts)
        print(module,len(src),sha256(src).hexdigest(),len(nvrtc.getPTX(h)))
    finally:
        print(nvrtc.getProgramLog(h));nvrtc.destroyProgram(h)


if __name__=='__main__':run(*sys.argv[1:])

