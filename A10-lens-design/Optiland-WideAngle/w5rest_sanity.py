"""Independent quick diagnostics for physical group reconstruction."""
from w5rest_chart import ROOT
import traceback,os
def run():
    assert os.sched_getaffinity(0)=={20} and os.nice(0)>=15
    from w5rest_heal import validate as heal
    from w5rest_inverse import validate as before
    from w5rest_abs import run as absorb
    errors={}
    for label,call,path in (('matched',heal,'heal'),('inverse',before,'inverse'),
                          ('absorber',absorb,'abs_smoke')):
        if (ROOT/('s4ash_'+path+'.json')).exists():continue
        try:call()
        except Exception as e:
            errors[label]=repr(e)
            traceback.print_exc()
    if errors:raise RuntimeError(errors)
if __name__=='__main__':run()
