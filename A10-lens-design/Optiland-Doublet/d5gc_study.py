"""Serial runs. A process-CPU budget, predeclared before scoring.

Each non-historical cohort writes independent checkpoints per completed arm.
Use d5gc_worker.sh to gate memory/thermal load. Do not run jobs concurrently.
"""
from pathlib import Path
import sys,traceback
from d5gc_match import check_runtime
from d5gc_experiment import run as original,matched

QUICK=('d5gc_factorial','all','89393,99211,106661',
       'T,B,TE,BE,TD,BD,TED,BED,R,A0,ES,E,D,ED,LD,XXD','96','.55')
def run(*tasks):
    check_runtime()
    failed=[]
    for task in tasks:
        print('step',task,flush=True)
        try:
            if task=='quad':
                from d5gc_quadratic import run as quadratic
                quadratic()
            elif task=='witness':
                from d5gc_witness import run as verify
                verify()
            elif task=='nopole':
                from d5gc_nopole import examples
                examples()
            elif task=='adaptive':
                from d5gc_adaptive import check as check_tangent
                check_tangent()
            elif task=='conicpilot':
                from d5gc_conicrace import run as run_conic
                run_conic()
            elif task=='resumetest':
                from d5gc_principalrace import execute
                execute()
            elif task=='factorial':
                matched(*QUICK)
            elif task in ('cold','paired','cross','broad'):
                original(task)
            else:raise ValueError(task)
        except Exception:
            failed.append(task)
            traceback.print_exc()
    if failed:raise RuntimeError(('Resume these tasks',failed))
if __name__=='__main__':run(*sys.argv[1:])
