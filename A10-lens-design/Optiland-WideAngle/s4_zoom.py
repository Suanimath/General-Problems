"""Study focusing freedom and paired absorption with the same bounded E/F chart."""
from x4focal import Zoom, refine, chart
from s4_lagrange import setup
from types import FunctionType
import sys,json
from pathlib import Path

def extended(src,dst,cap='.99975',floor='.30',mode='full',guard='.60'):
    def regular(key,**kw):
        cfg=json.loads(Path('models/'+key+'.json').read_text())
        kw.update(limits=(cfg['efl'],cfg['fno']),guard=float(guard),gridstep=.125)
        job,x=setup(key,**kw)
        job.cap_limit=float(cap);job.dlimit=.019998
        assert 0.<job.cap_limit<=.99996
        return job,x
    def clone(f,**opts):
        return FunctionType(f.__code__,dict(f.__globals__,**opts),f.__name__,f.__defaults__)
    wrapped=clone(refine,chart=clone(chart,design_point=regular))
    wrapped(src,dst,floor,mode,'split')

if __name__=='__main__':
    for p in sys.argv[1:]:extended(*p.split(','))

