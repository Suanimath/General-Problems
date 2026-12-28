"""Air-spaced, common-curvature variant. Bind only the algebraic reset kernel."""
from types import FunctionType
from pathlib import Path
from functools import lru_cache
import sys
import r3_refract as base

def bind(f,**updates):
    return FunctionType(f.__code__,dict(f.__globals__,**updates),f.__name__,f.__defaults__)

def source():
    return dict(base.source(),**{name:base.ab.h(name)for name in ('r3_aircontact.py','r3_aircontact.cu')})

@lru_cache(None)
def gpu():
    import cupy as cp
    return cp.RawKernel(Path('r3_aircontact.cu').read_text(),'aperture',
        options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))

freeze=bind(base.freeze,source=source)
plan=bind(base.plan,source=source)
setup=bind(base.setup,gpu=gpu)
solve=bind(base.solve,setup=setup,plan=plan)

if __name__=='__main__':
    dict(freeze=freeze,solve=solve)[sys.argv[1]](*sys.argv[2:])

