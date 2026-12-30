"""Two switch constraints in the GPU active set with a reused-Jacobian corrector."""
import argparse
from pathlib import Path
import time
from w6gpu import cp, get, getstate, ident, save, pulse, NV, NC, NY, NZ
from w6opt import Solver, HISTORY, NUMD, TRIALS, LOGS
from w6struct import Structure, adapt, TERMS, OBS, COUNTS, ARMS, BRANCHES, destination


class Lock(Structure):
    def __init__(self,b,order,rim):
        Solver.__init__(self,order,rim,guide=True,extra=('w6struct.cuh','w6structlock.cuh'),
                        adapt=adapt,env_size=63)
        self.nr+=len(TERMS)
        self.batch=b
        self.plans=cp.zeros((b,len(TERMS),4))
        self.locks=cp.zeros((b,4))
        self.counts=cp.zeros((b,len(COUNTS)))
        self.K('setguide',(1,),1,0)

    def evaluate(self,x):
        r,c,q=super().evaluate(x)
        self.K('S6lock_apply',(len(x),),1,self.locks,self.observations,len(x)//self.batch,c,q)
        return r,c,q

    def inspect(self,x):
        r,c,q=self.evaluate(x)
        chk=cp.empty((len(x),2))
        diag=cp.empty((len(x),9))
        self.K('rescheck',(len(x),),256,r,q,chk)
        self.K('S6lock_diag',(len(x),),1,self.observations,c,q,self.locks,diag)
        pulse()
        from w6guide import dumpq
        report=dict(quality=dumpq(q),residual_identity=chk.get().tolist(),
                    observations=self.observations.get().tolist(),contacts=diag.get().tolist())
        return report,self.observations,q

    def corrected(self,x,steps,limit,ridge,minimum,a):
        b=len(x)
        best=x.copy()
        bq=cp.empty((b,NY))
        lm=cp.empty(b)
        history=cp.empty((steps,b,LOGS))
        soc=cp.empty_like(history)
        dirs=cp.empty((b,NUMD,NZ+NC+8))
        trial=cp.empty((b*TRIALS,NV))
        self.K('reset0',(b,),1,bq,lm,ridge)
        for i in range(steps):
            r,c,q,J,G,H,fail=self.stencil(x)
            # Same full stencil and two trial passes for each arm.
            for correct in (False,True):
                if correct:
                    u,m,p=self.evaluate(x)
                    self.K('S6lock_correct',(NZ,b),128,u,m,p,J,H,c,q,fail)
                    damp=cp.full(b,a.correct_ridge,dtype=cp.float64)
                    radius=a.correct_limit
                    log=soc[i]
                else:
                    damp=lm
                    radius=limit
                    log=history[i]
                self.K('solve',(b,NUMD),128,H,G,c,fail,damp,dirs)
                self.K('trial',(b,),32,x,trial,dirs,radius)
                _,d,y=self.evaluate(trial)
                self.K('select0',(b,),1,x,trial,q,c,y,d,dirs,fail,radius,damp,log,best,bq,minimum)
                if b>=3 or correct:
                    pulse()
        pulse(force=True)
        return best,bq,history,soc


def main(a):
    files=[Path(a.out)]+[destination(a.out,k) for k in a.arms]
    if len(set(files))!=len(files) or any(p.exists() for p in files):
        raise FileExistsError('Use a new file stem')
    if len(a.source)==1:
        cases=[(a.source[0],k) for k in a.branch]
    elif len(a.branch)==1:
        cases=[(k,a.branch[0]) for k in a.source]
    elif len(a.source)==len(a.branch):
        cases=list(zip(a.source,a.branch))
    else:
        raise ValueError('Use one branch per input')
    b=len(cases)
    if not 1<=b<=8:
        raise ValueError('Expected 1 to 8 starts')
    seeds=[getstate(k) for k,_ in cases]
    for s in seeds:
        if (s.get('air34') or s.get('stop_surface',5)!=5 or not s.get('physical_stop',True)
                or s.get('material_relaxation') or len(s['glass'])!=8 or None in s['glass']
                or s['glass'][2]==s['glass'][3]):
            raise ValueError('Real glass and E3/E4 common stop required')
    start=time.monotonic()
    doc=dict(settings=vars(a),cases=cases,device=ident(),official=False,
             count_fields=COUNTS,history_fields=HISTORY,terms=TERMS,observation_fields=OBS,
             observations='Order and units as in W6_STRUCT.md',
             count_note='Feasible count uses original physical inequalities before temporary locks',
             contact_fields=('minimum_constraint_index minimum_constraint_slack F '
                             '100_times_taper F_minus_goal taper_minus_goal '
                             'exit_is_largest gap_narrowest_at_rim proxy_feasible').split(),
             lock_fields='F_goal taper_goal use_F use_taper'.split(),
             score_type='Compressed 256-grid proxy. Only release is ranked.',arms=[])
    print('W6 active exchange',doc,flush=True)
    engine=Lock(b,tuple(a.order),a.rim)
    x0=engine.initial(seeds)
    doc['start'],base=engine.calibrate(x0,a.delta)
    routes=cp.asarray([BRANCHES.index(k) for _,k in cases],cp.int32)
    doc['setup_wall_s']=time.monotonic()-start
    save(a.out,doc)
    for arm in a.arms:
        t=time.monotonic()
        x=x0.copy()
        engine.plans.fill(0.)
        engine.locks.fill(0.)
        engine.counts.fill(0.)
        ctl=ARMS.index(arm)
        result=dict(arm=arm,stages=[])
        doc['arms'].append(result)
        for stage in range(1,a.stages+1):
            engine.K('S6target',(b,),32,base,routes,ctl,stage,a.stages,a.push,engine.plans)
            engine.K('S6lock_setup',(b,),1,base,routes,ctl,stage,a.stages,engine.plans,engine.locks)
            engine.K('setguide',(1,),1,a.guide)
            _,_,history,soc=engine.corrected(x,a.steps,a.limit,a.ridge,1.e-10,a)
            aug,obs,q=engine.inspect(x)
            plan=engine.plans.copy()
            engine.K('S6update',(b,),32,engine.plans,obs,q)
            p,l=engine.plans,engine.locks
            engine.plans,engine.locks=cp.zeros_like(p),cp.zeros_like(l)
            engine.K('setguide',(1,),1,0)
            free,_,_=engine.inspect(x)
            engine.plans,engine.locks=p,l
            row=dict(stage=stage,targets=plan.get().tolist(),locks=l.get().tolist(),
                     augmented=aug,ordinary=free,history=history.get().tolist(),
                     correction=soc.get().tolist(),states=x.get().tolist())
            result['stages'].append(row)
            result.update(counts=engine.counts.get().tolist(),wall_s=time.monotonic()-t)
            save(a.out,doc)
            print('locked',arm,stage,aug['contacts'],[(z['proxy'],z['aligned']) for z in free['quality']],flush=True)
        engine.plans.fill(0.)
        engine.locks.fill(0.)
        engine.K('setguide',(1,),1,0)
        best,bq,history,soc=engine.corrected(x,a.polish,.42,1.e-7,1.e-13,a)
        result.update(engine.report(x,best,bq,history))
        # The ordinary report helper assumes exactly ten trials per step.
        # Override those two labels to account for the correction evaluations.
        result['per_state'].update(trial_count=2*TRIALS,evals=a.polish*(engine.ns+2*TRIALS+1)+1)
        result.update(correction=soc.get().tolist())
        result['last_physical'],_,_=engine.inspect(x)
        check,_,_=engine.inspect(best)
        w=result['winner']
        for i,row in enumerate(result['rows']):
            row.update(input=cases[i][0],branch=cases[i][1],glass=seeds[i]['glass'])
        if w!=-1:
            lead=result['rows'][w]
            result['winner_check']={k:v[w] for k,v in check.items()}
            dest=destination(a.out,arm)
            if dest.exists():
                raise FileExistsError(dest)
            save(dest,dict(lead['best'],glass=lead['glass'],source=a.out,arm=arm,official=False,
                           quality=lead['feasible_quality'],air34=False,physical_stop=True,stop_surface=5))
            result['candidate']=str(dest)
        else:
            result['winner_check']=None
        result.update(counts=engine.counts.get().tolist(),wall_s=time.monotonic()-t)
        doc['wall_s']=time.monotonic()-start
        save(a.out,doc)
        print('release',arm,w,[z['feasible_quality']['proxy'] for z in result['rows']],
              result['last_physical']['contacts'],result['counts'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',nargs='+',default=['runs/w6margin2.best.json'])
    p.add_argument('--branch',nargs='+',choices=BRANCHES,default=['both'])
    p.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS))
    p.add_argument('--order',type=int,nargs=4,default=[7,9,6,8])
    p.add_argument('--rim',type=int,default=16)
    p.add_argument('--stages',type=int,default=4)
    p.add_argument('--steps',type=int,default=4)
    p.add_argument('--polish',type=int,default=22)
    p.add_argument('--push',type=float,default=.009)
    p.add_argument('--guide',type=int,choices=[0,1,2],default=2)
    p.add_argument('--limit',type=float,default=.55)
    p.add_argument('--ridge',type=float,default=3.e-7)
    p.add_argument('--correct-limit',type=float,default=.12)
    p.add_argument('--correct-ridge',type=float,default=1.e-5)
    p.add_argument('--delta',type=float,default=2.e-5)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    if (a.stages<3 or min(a.steps,a.polish,a.rim)<1 or min(a.order)<2 or
        not (a.push>0 and a.delta>0 and a.limit>0 and a.ridge>0
             and a.correct_limit>0 and a.correct_ridge>0)):
        raise ValueError('Check steps, damping and grid')
    main(a)
