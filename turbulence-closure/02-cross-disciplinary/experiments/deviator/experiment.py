"""Use the reserve archive with a stronger matched numerical compression on both sides."""
from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
import os
from roster import C,LOCK,INPUT_PLAN,plan,BASE,RESERVE,HERE,common,digest


@contextmanager
def bind(module,**params):
    old={k:getattr(module,k) for k in params}
    try:
        for k,v in params.items():
            setattr(module,k,v)
        yield
    finally:
        for k,v in old.items():
            setattr(module,k,v)


def engines():
    import executor
    from engine import Velocity,Standard,Protected,kernels
    from runner import build
    from law import DT

    class Forecast(executor.Executor):
        def __init__(self,j,n,b):
            if not j.compressed:
                super().__init__(j,n,b)
                return
            self.frames=0
            self.j=j
            self.engines=[]
            self.setup={}
            for t in ([0,j.pulse] if j.pulse else [0]):
                args=dict(n=n,batch=b,spin=j.spin)
                if j.main:
                    p=j.early if t<j.pulse else j.main
                    e,r=build(create=Velocity,src=j.src,p=p,**args)
                else:
                    z=j.baseline
                    if z.family=="guard":
                        args["protect"]="radial"
                    e,r=build(create=Protected if z.family=="guard" else Standard,
                              model=z.model,k=j.rate(t),interval=DT[j.src],tail=z.tail,
                              jh_gain=z.jh_gain,**args)
                if (e.k!=j.rate(t) or e.dt!=DT[j.src]/j.rate(t) or e.nu!=.001
                      or sum(v for v,f in e.charges[:2])!=j.channels):
                    raise ArithmeticError("incorrect grid, rate or transform plan")
                self.engines.append(e)
                for key in ("setup_s","buffer_bytes"):
                    self.setup[key]=self.setup.get(key,0)+r[key]
                self.setup.setdefault("free_before",r["free_before"])
                self.setup["free_after"]=r["free_after"]

    def compile_plan(jobs):
        start=perf_counter()
        jobs=list(jobs)
        executor.compile_plan(jobs)
        for j in jobs:
            if j.compressed:
                kernels(C.n,2.,j.main.scheme if j.main else "wide4",j.spin)
        return perf_counter()-start
    return Forecast,compile_plan


def predict(out,folder,cache,resume):
    from cohort import launch_fields
    import march
    jobs,cfg=plan()
    stamp=march.sources(common.KEYS["whole"])
    version=[LOCK,INPUT_PLAN]
    version.extend(HERE/p for p in ("experiment.py","roster.py","engine.py","generate.py",
          "factor.py","bounds/stress.py","project.cu","spin.cu","validate.py",
          "validation/validation.csv","validation/hardware.json","REGISTER.md","DERIVATION.md"))
    version.extend(RESERVE/p for p in ("cohort.py","study.py","panel.py","proposals.py",
          "REGISTER.md","TUNE.md","SPLIT.md","source/cache.py","source/catalog.py",
          "source/stream.py","tuning/plan.json","tuning/selection.csv","tuning/batches.csv",
          "tuning/choice.json","tuning/windows.csv"))
    stamp.update({os.path.relpath(p,BASE):digest(p) for p in version})
    make,compile_plan=engines()
    with bind(march,launch_fields=launch_fields,participants=lambda c:(jobs,cfg),
              sources=lambda c:stamp,compile_plan=compile_plan,Executor=make):
        march.run(folder,out/C.name,cache/C.name,C,resume)


def score(**args):
    import study
    with bind(study,authorized=plan):
        study.score(**args)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    q=p.add_subparsers(dest="mode",required=True)
    for name in ("predict","score","tables"):
        a=q.add_parser(name)
        a.add_argument("--out",type=Path,required=True)
        if name=="score":
            for k in ("work","spool"):
                a.add_argument("--"+k,type=Path,required=True)
        if name!="tables":
            for k in ("folder","cache"):
                a.add_argument("--"+k,type=Path,required=True)
        if name=="predict":
            a.add_argument("--resume",action="store_true")
    args=vars(p.parse_args())
    (predict if args.pop("mode")=="predict" else score)(**args)
