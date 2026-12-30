"""Audit and repair physical-gauge cancellation in the frozen screening arm.

The host implementation constructs the physical prescription through
a paraxial scale and normalized defocus. Near zero system power that
representation may lose absolute precision, even for a perfectly known
physical prescription. Do not loosen the frozen geometry assertion or
use a shifted prescription as the result. Instead measure the actual
scale and pupil; reapply the requested scale and absolute back distance
through the existing native parameterization and rerun the trace. Every
attempt debits the same CPU budget, optical count and failure counter.
"""
from types import FunctionType
from time import process_time
import sys,os,numpy as np
from r5rest_trace import beam,count,qc,OUT
from r5rest_engine import Work,End
import r5rest_bench as bench
import r5rest_frozen as fixed

class View:
    def __init__(self,solver,w,force=False):
        self.s=solver;self.w=w;self.force=force
        self.slot=w.slot;self.stats=w.stats
    def raw(self,y,mask,k):
        assert not mask and self.slot==11
        w=self.w;f=self.s;b=beam(mask,k,self.slot)
        if self.force:
            # Deliberate calibration error for the control test only.
            y=y.copy();y[24]+=.003
            b.cfg[0]*=1.+3.e-6
            if f.strict:b.cfg[1]*=1.-4.e-6
        for j in range(3):
            w.check()
            z=w.raw(y,mask,k)
            if z is None:return None
            d=float(abs(b.S[:24]-f.orig).max())
            e=float(abs(b.S[42]-f.radius)) if f.strict else 0.
            if np.isfinite(d+e) and max(d,e)<2.e-9:
                if j:self.stats['gauge_repaired']+=1
                return z
            if j==2 or not np.isfinite(d+e) or b.S[44]<=0. or b.S[42]<=0.:break
            self.stats['gauge_retries']+=1
            ratio=f.scale/b.S[44]
            y=y.copy()
            y[24]+=(f.bfd/f.scale-b.S[23]/b.S[44])/.05
            b.cfg[0]*=ratio
            if f.strict:b.cfg[1]*=ratio*b.S[42]/f.radius
        self.stats['gauge_invalid']+=1
        return None

class Calibrated(fixed.Fixed):
    def evaluate(self,w,I,k=5):
        return super().evaluate(View(self,w),I,k)
def validate():
    assert os.sched_getaffinity(0)=={20} and os.nice(0)>=15
    doc=[]
    for source in bench.KEYS:
        for strict in (False,True):
            w=Work(4.)
            solver=fixed.Fixed(source,strict)
            before=solver.evaluate(w,solver.I)
            after=solver.evaluate(View(solver,w,force=True),solver.I)
            assert after and before
            b=beam(0,5,11)
            d=float(abs(b.S[:24]-solver.orig).max())
            e=float(abs(b.S[42]-solver.radius))
            diff=abs(before.rms-after.rms)
            assert w.stats['gauge_repaired']==1 and w.stats['trace_calls']==3 and d<2.e-9 and e<2.e-9 and diff<1.e-8
            doc.append(dict(source=source,strict=strict,geom=d,radius=e,rms_difference=diff,
                stats=w.stats,counters=count(),cpu=process_time()-w.start))
    print('gauge validation',len(doc),max(x['geom'] for x in doc),flush=True)
    qc.save(OUT/'gauge_validation.json',doc)
def run(tag='test',*args):
    if tag=='test':return validate()
    # The frozen benchmark and its old precommits stay byte-for-byte
    # intact. Activate exactly one new class inside the screen entry
    # point and include this file in the new experiment precommit.
    screen=fixed.screen
    digest=bench.digest
    d={**screen.__globals__,'Fixed':Calibrated}
    fixed.screen=FunctionType(screen.__code__,d,screen.__name__,screen.__defaults__,screen.__closure__)
    bench.digest=lambda paths:digest([*paths,'r5rest_repair.py'])
    try:return bench.run(tag,*args)
    finally:fixed.screen=screen;bench.digest=digest
if __name__=='__main__':run(*sys.argv[1:])
