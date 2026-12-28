"""Second variation in the same 256-grid OTF and control coordinates."""
import curvature as jet
from moments import energy
from pathlib import Path
import os,sys
_setup=jet.setup
def prepared(key):
    job,y,v=_setup(key)
    energy(job,256,10,8)
    return job,y,v

def run(key,n='7',m='8'):
    assert key.startswith('x4')and not Path('models/'+key+'_curvature.npz').exists()
    os.environ.update(WIDE_DISCRETE='256',JET_N=n,JET_M=m)
    jet.setup=prepared
    try:jet.profile(key)
    finally:jet.setup=_setup
if __name__=='__main__':run(*sys.argv[1:])

