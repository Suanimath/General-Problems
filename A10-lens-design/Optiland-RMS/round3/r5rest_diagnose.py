"""Replay the aborted screening prefix and log the first numerical condition failure."""
import numpy as np
import os,sys
from r5rest_engine import Work,qc
from r5rest_frozen import Fixed,screen
from r5rest_bench import MODES
def run(key='f4n1',seed='31',seconds='1.8'):
    assert os.sched_getaffinity(0)=={20} and os.nice(0)>=15
    method=np.random.default_rng([int(seed),0,713]).permutation(MODES)[1]
    assert method in ('siew','inverse','frozen')
    events=[]
    def diagnostic(self,w,I,k=5):
        try:return before(self,w,I,k)
        except AssertionError as e:
            tb=e.__traceback__.tb_next
            scope=tb.tb_frame.f_locals
            a=scope['oracle']
            d=self.orig-a.S[:24]
            o=dict(names=qc.desc(I),C=scope['C'],A=scope['A'],fno=scope['fno'],efl=scope['efl'],
                   geom_error=d.tolist(),stop_error=float(a.S[42]-self.radius),scale_error=float(a.S[44]-self.scale),
                   count=w.stats['forward'],defocus=scope['g'][24])
            if not events:print('first failure',o,flush=True)
            events.append(o)
            return None
    before=Fixed.evaluate
    Fixed.evaluate=diagnostic
    work=Work(float(seconds))
    ranked,log=screen(work,key,int(seed),method=='frozen',inverse=method=='inverse')
    z=dict(key=key,method=str(method),seed=int(seed),stats=work.stats,failures=len(events),sample=events[:16])
    print('summary',method,z['stats'],len(events),flush=True)
    qc.save('r5rest_runs/conditioning.json',z)
if __name__=='__main__':run(*sys.argv[1:])
