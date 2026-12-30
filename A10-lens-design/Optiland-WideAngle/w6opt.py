"""Constrained W6 geometry search. All model, direction, merit and winner decisions are CUDA kernels."""
from pathlib import Path
import time
from w6gpu import Core, NV, NZ, NY, NC, QKEYS, getstate, get, unpack, save, cp, ident, pulse
NS,NUMD,TRIALS,LOGS=59,2,10,16
HISTORY=('initial slack0 new slack1 gain fraction eta norm active dual_iterations '
         'primal_l1 complementarity_l1 stationarity_l1 rejected_trial_count invalid_columns best').split()

class Solver(Core):
    def __init__(self,*args,extra=(),**kwargs):
        super().__init__(*args,extra=('w6solve.cuh',*extra),**kwargs)

    def stencil(self,states):
        b=len(states)
        NS,NZ=self.ns,self.nz
        var=cp.empty((b,NS,NV))
        self.K('variations',(b,),64,states,var)
        r,c,q=self.evaluate(var.reshape(b*NS,NV))
        J=cp.empty((b,NZ,self.nr))
        G=cp.empty((b,NC,NZ))
        fail=cp.zeros(b,cp.int32)
        H=cp.empty((b,NZ+1,NZ))
        self.K('finite',(NZ,b),256,r,c,q,J,G,fail)
        self.K('normal',(NZ,NZ+1,b),128,r,J,H)
        return r,c,q,J,G,H,fail

    def epoch(self,states,steps,limit=.35,eta=1.e-7,minimum=1.e-13,verbose=False):
        b=len(states)
        NZ=self.nz
        bestq=cp.empty((b,NY))
        best=states.copy()
        lm=cp.empty(b)
        log=cp.empty((steps,b,LOGS))
        self.K('reset0',(b,),1,bestq,lm,eta)
        dirs=cp.empty((b,NUMD,NZ+NC+8))
        trial=cp.empty((b*TRIALS,NV))
        for j in range(steps):
            r,c,q,J,G,H,fail=self.stencil(states)
            self.K('solve',(b,NUMD),128,H,G,c,fail,lm,dirs)
            self.K('trial',(b,),32,states,trial,dirs,limit)
            u,d,p=self.evaluate(trial)
            self.K('select0',(b,),1,states,trial,q,c,p,d,dirs,fail,limit,lm,log[j],best,bestq,minimum)
            if b>=4 or j%3==2:pulse()
            if verbose and (j==0 or j%10==9 or j+1==steps):print('GN',j,get(log[j,0]),flush=True)
        pulse(force=True)
        return best,bestq,log

    def report(self,states,best,bestq,log):
        b=len(states)
        NS,NZ=self.ns,self.nz
        n=len(log)
        r,c,q=self.evaluate(states)
        win=cp.empty(1)
        self.K('winner',(1,),1,bestq,b,win)
        pulse()
        index=int(get(win)[0])
        res=[]
        for i in range(b):
            res.append(dict(last=unpack(get(states[i])),best=unpack(get(best[i])),
                            quality=dict(zip(QKEYS,get(q[i]))),feasible_quality=dict(zip(QKEYS,get(bestq[i]))),
                            history=[get(log[k,i]) for k in range(n)]))
        return dict(winner=index,rows=res,history_keys=HISTORY,
                    per_state=dict(steps=n,geometry_variables=NZ,trial_count=TRIALS,
                                   pupil_order=self.order,rim=self.rim,
                                   rays_per_eval=12*(self.np+5+self.rim)+33,evals=n*(NS+TRIALS)+1))

def experiment(args):
    start=time.monotonic()
    seeds=[getstate(k) for k in args.source]
    engine=Solver()
    out={'device':ident(),'mode':'Optical proxy CUDA FP64 (no CPU judge)','sources':args.source}
    print(out,flush=True)
    states,_=engine.init(seeds)
    b,q,log=engine.epoch(states,args.steps,verbose=True)
    out.update(engine.report(states,b,q,log))
    out['wall_s']=time.monotonic()-start
    for key,s,r in zip(args.source,seeds,out['rows']):
        print(key,r['quality']['proxy'],r['quality']['slack'],r['feasible_quality']['proxy'],flush=True)
        r.update(source=key,glass=s.get('glass'))
    save(args.out,out)
