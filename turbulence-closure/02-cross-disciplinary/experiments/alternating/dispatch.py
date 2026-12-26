"""Share the clock, checkpoints and status handling with both preceding experiments."""
from dataclasses import replace
from time import perf_counter
import sys
from design import Design,ROOT

DEV=ROOT/"deviator"
sys.path.insert(0,str(DEV))
import roster as previous
from roster import C,common,digest,INPUT_PLAN,RESERVE,SEED,Entrant
from experiment import engines,bind
from cohort import write_j
from proposals import alias


def make(tag,p):
    return Entrant(tag,"kf",p,replace(p,k=2*p.k,cap=.088))


def implementation():
    import executor
    from two_grid import Interlaced,kernels
    Old,compile_old=engines()
    Original=executor.Executor

    class New(Original):
        def __init__(self,j,n,b):
            with bind(executor,Four=Interlaced):
                super().__init__(j,n,b)

    def prepare(j,n,b):
        return (New if isinstance(j.main,Design) else Old)(j,n,b)

    def compile_plan(jobs):
        start=perf_counter()
        values=list(jobs)
        compile_old([j for j in values if not isinstance(j.main,Design)])
        seen=set()
        for j in values:
            if isinstance(j.main,Design):
                p=j.main
                if p.scheme not in seen:
                    executor.compile_step(p.scheme)
                    seen.add(p.scheme)
                kernels(p.formula,p.width,p.tiles)
        return perf_counter()-start

    return prepare,compile_plan
