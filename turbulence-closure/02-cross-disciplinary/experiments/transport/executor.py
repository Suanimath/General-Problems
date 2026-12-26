"""One live engine per step size and scheme, sharing the same stop and timing code."""
from time import perf_counter
from contract import DT,Entrant,Model
from law import NU,AXIS
from propagate import Four,compile_step
from runner import Plan,create,build,cp,EdgeCN,compile_all,classic


def compile_plan(jobs):
    s=perf_counter()
    compile_all()
    for j in jobs:
        if j.main:
            compile_step(j.main.scheme)
    return perf_counter()-s


class Executor(Plan):
    def __init__(self,j,n,b):
        self.frames=0
        self.j=j
        self.engines=[]
        self.setup={}
        for t in ([0,j.pulse] if j.pulse else [0]):
            k=j.rate(t)
            if j.main:
                p=j.early if t<j.pulse else j.main
                e,r=build(create=Four,src=j.src,n=n,p=p,batch=b)
            elif j.src=="kf":
                e,r=create(j.baseline,n,b,k,j.steps(t))
            else:
                z=j.baseline
                e,r=build(create=EdgeCN,n=n,model=z.model,batch=b,k=k,tail=z.tail,
                          edge=z.edge,atten=z.atten,jh_gain=z.jh_gain,
                          interval=DT[j.src],nu=NU[j.src],axis=AXIS[j.src])
                if abs(classic(z.model,n)-z.fft(n))>1.e-10:
                    raise ValueError("invalid cost")
            if e.k!=k or e.dt!=DT[j.src]/k or e.nu!=NU[j.src] or e.batch!=b:
                raise ArithmeticError("time, equation or batch mismatch")
            self.engines.append(e)
            for key in ("setup_s","buffer_bytes"):
                self.setup[key]=self.setup.get(key,0)+r[key]
            if "free_before" not in self.setup:
                self.setup["free_before"]=r["free_before"]
            self.setup["free_after"]=r["free_after"]


def after_recovery(plan,t):
    """A checkpoint contains all three V's. Do not inadvertently do RK again."""
    if plan.j.main and t:
        plan.current(t).restart=False
    if t==plan.j.pulse and plan.j.early:
        plan.current(t+1).restart=True
