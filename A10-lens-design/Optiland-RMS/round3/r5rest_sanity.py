"""Short CPU-guarded adapter and covariance diagnostics."""
import traceback,os
from r5rest_trace import qc,OUT
def run():
    assert os.sched_getaffinity(0)=={20} and os.nice(0)>=15
    from r5rest_diagnose import run as first
    from r5rest_repair import validate as fix
    from r5rest_momentum import validate as momentum
    errors={}
    for label,call,path in (('old_prefix',first,'conditioning.json'),('frozen_repair',fix,'gauge_validation.json'),
                            ('momentum',momentum,'momentum.json')):
        if (OUT/path).exists():continue
        try:call()
        except Exception as e:
            errors[label]=repr(e)
            traceback.print_exc()
    if errors:raise RuntimeError(errors)
if __name__=='__main__':run()
