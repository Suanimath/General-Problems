"""Route the fixed controls and packed-memory experiments through the same scheduler."""
from dataclasses import replace
from time import perf_counter
import sys
from lattice import HERE,Memory,ROOT,TRANSPORT

DEV=ROOT/"deviator"
sys.path.insert(0,str(DEV))
import roster as previous
from roster import C,SEED,INPUT_PLAN,RESERVE,common,Entrant,digest
from experiment import bind,engines
from cohort import write_j


def make(tag,p):
    if not isinstance(p,Memory):
        raise ValueError("packed model required")
    return Entrant(tag,"kf",p,replace(p,k=p.k*2,cap=.088 if p.cap else 0.))


def implementation():
    import executor
    from padded import Packed,kernels
    old,compile_old=engines()
    standard=executor.Executor

    class PackedPlan(standard):
        def __init__(self,j,n,b):
            with bind(executor,Four=Packed):
                super().__init__(j,n,b)
            if any(e.nf!=2 or e.preset.subset!=j.main.subset for e in self.engines):
                raise ArithmeticError("invalid solver at the step-size transition")

    def prepare(j,n,b):
        if isinstance(j.main,Memory):
            return PackedPlan(j,n,b)
        return old(j,n,b)

    def compile_plan(jobs):
        start=perf_counter()
        jobs=list(jobs)
        compile_old([j for j in jobs if not isinstance(j.main,Memory)])
        executor.compile_step("wide4")
        kernels(C.n)
        return perf_counter()-start

    return prepare,compile_plan
