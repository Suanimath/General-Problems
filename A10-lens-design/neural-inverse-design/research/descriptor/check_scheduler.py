"""Host-only scheduling unit test. Non-optical deterministic sphere, no published scores."""
from gpu_cohort import *
from gpu_ldg import Author
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from lensgopt.optimization.ldg_ea.bipop_cmaes import BIPOPCMAESOptimizer
from lensgopt.optimization.ldg_ea._optimizer_base import run_optimizer_with_timing
import cma

def sphere(x,g):
    a=np.zeros(len(x))
    for i in range(18):a+=(x[:,i]-.02*g[:,i%6])**2
    return a

class Toy:
    batched_cma=Author.batched_cma
    def __init__(self):
        self.rc=SimpleNamespace(counts={},wrap=lambda label,fn,batch:fn)
        self.fmin=cma.fmin2
        self.invalid=1e12
        self.pending=deque()
        self.calls={}
        self.packet_time=0.
    def get(self,**kw):return SimpleNamespace(factory=SimpleNamespace(make_vmap_loss=lambda:sphere))
    def block(self,points):return ask(self,points)
    def run(self,k):
        self.ids=np.arange(k,k+6,dtype=float)
        self.calls={}
        xhist=[];fhist=[]
        def obj(x):
            if self.pending:
                z,f=self.pending.popleft()
                require(np.array_equal(x,z),'order')
            else:f=float(sphere(x[None],self.ids[None])[0])
            xhist.append(np.asarray(x).copy())
            fhist.append(f)
            return f
        opt=BIPOPCMAESOptimizer(bounds=np.tile([-2.,2.],(18,1)),maxfevals=1300+k*3,
            maxrestarts=9,random_seed=3217+k*17,archive_epsilon=.001,target_tol_fun=1e6,tolfun=1.e-11,tolx=1.e-11,
            cma_options={'maxiter':31})
        xx,ff,cost=run_optimizer_with_timing(opt,obj)
        return np.array(xhist),np.array(fhist),xx,ff

def run(count=25):
    model=Toy()
    truth=[model.run(i) for i in range(count)]
    cma.fmin2=model.batched_cma
    try:
        with TemporaryDirectory() as d:
            for epoch in range(2):
                path=Path(d)
                tape=Tape(path/'tape.bin','sphere')
                slots=[Slot(model,lambda k=k:model.run(k),k) for k in range(count)]
                stats=launch(model,slots,tape,path/'live.json')
                print(stats)
                require((epoch==0)==(tape.reused==0),'resume')
                for k,row in enumerate(slots):
                    for i,(x,y) in enumerate(zip(truth[k],row.finished,strict=True)):
                        require(np.array_equal(x,y),f'scheduler changed {k} {i}')
                require(sum(len(q[2]) for q in truth)>count,'restart test did not restart')
    finally:cma.fmin2=model.fmin
    print('identical',len(truth),sum(len(q[0]) for q in truth),'candidates',sum(len(q[2]) for q in truth),'restarts')

if __name__=='__main__':run()

