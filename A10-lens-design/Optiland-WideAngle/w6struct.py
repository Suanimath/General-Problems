"""Physically measured pupil transport across two changes of active geometry.

Launch through ../o6submit.sh. Only CUDA performs numerical optical work,
including selection, material checks, derivative checks and run counters.
"""
import argparse
from pathlib import Path
import time

from w6gpu import cp, get, getstate, ident, lens, flat, save, upload, pulse, NV, NC, NY, NZ
from w6guide import dumpq
from w6margin2 import adapt as margin2
from w6opt import Solver, HISTORY
from w6search import book

ARMS = ('plain', 'mechanical', 'joint')
BRANCHES = ('blank', 'air', 'both', 'deep', 'power')
TERMS = ('exit_minus_other_footprint_mm sag7_minus_sag8_mm log_30T_U log_30T_W_mm '
         'depth3_30T log_20T_U log_30S_U depth_total_30T minus_E3_front_power').split()
OBS = TERMS + ('R4_mm R6_mm R7_mm gap_center_mm gap_edge_mm c_joint stop_radius_mm '
               'stop_A cap_fraction combined_power_78 c7 c8 depth3_30T_F '
               'depth3_30T_d depth3_30T_C').split()
COUNTS = 'models launched_rays aiming_passes bad_models feasible_models'.split()


def adapt(source):
    # Restrict injection to the search module in memory. In particular,
    # never modify w6audit or material tables, including on disk.
    source = margin2(source)
    for before, after in (
        ('struct Hit {double x,y,u,v,s,logA;};',
         'struct Hit {double x,y,u,v,s,logA,yin,ell3;};'),
        ('double x=x0,y=y0,z=0,i=0,j=sn,k=cs,op=sn*y0,atten=0,n=1.,walk=1e3;',
         'double x=x0,y=y0,z=0,i=0,j=sn,k=cs,op=sn*y0,atten=0,n=1.,walk=1e3,ell3=0.;'),
        ('if((p&1)||p==6)atten+=L.al[3*((p-1)>>1)+w]*t;',
         'if((p&1)||p==6)atten+=L.al[3*((p-1)>>1)+w]*t; if(p==6)ell3=t;'),
        ('hit={x+t*i,y+t*j,i,j,op+t,-.5*atten};',
         'hit={x+t*i,y+t*j,i,j,op+t,-.5*atten,y0,ell3};'),
        ('double h[16], walk, dist[ND];', 'double h[16], walk, dist[ND], edge[3][4];'),
        ('(18+ND)*sizeof(double)', '(18+ND+12)*sizeof(double)'),
        ('refs[b*12+j]=a;', '''refs[b*12+j]=a;
    if(j>=9){
       double depth=L.al[6+w]*(.5*(cr[1].ell3+cr[2].ell3)-cr[0].ell3);
       env.edge[w][0]=cr[1].yin-cr[2].yin;
       env.edge[w][1]=depth;
       env.edge[w][2]=2.*cr[0].logA-cr[1].logA-cr[2].logA;
       env.edge[w][3]=depth;
    }'''),
        ('NR=8*(3*NQ+1);','NR=8*(3*NQ+1)+9;'),
        # At the tight margin2 engineering guard the old 5e-5 radicand
        # floor can change edge thickness even on an admissible sphere.
        ('sqrt(fmax(5e-5,1.-sq(c*r)))','sqrt(fmax(1.e-10,1.-sq(c*r)))'),
    ):
        if source.count(before)!=1:
            raise ValueError('Unexpected W6 source layout at '+before)
        source=source.replace(before,after)
    old='double *res=r+si*(3*NQ+1);'
    if source.count(old)!=2:
        raise ValueError('W6 residual indexing')
    return source.replace(old,'double *res=r+b*NR+s*(3*NQ+1);')


class Structure(Solver):
    def __init__(self,batch,order,rim):
        super().__init__(order,rim,guide=True,extra=('w6struct.cuh',),adapt=adapt,env_size=63)
        self.nr+=len(TERMS)
        self.batch=batch
        self.plans=cp.zeros((batch,len(TERMS),4),cp.float64)
        self.counts=cp.zeros((batch,len(COUNTS)),cp.float64)
        self.K('setguide',(1,),1,0)

    def initial(self,seeds):
        labels,table=book()
        ids=cp.asarray([[labels.index(k) for k in s['glass']] for s in seeds],cp.int32)
        b=len(seeds)
        inp=upload(flat([lens(s) for s in seeds])).reshape(b,NV)
        bad=cp.zeros(b,cp.int32)
        self.K('S6check',(b,),1,inp,table,ids,bad)
        states=cp.empty_like(inp)
        z=cp.empty((b,NZ))
        self.K('init0',(b,),1,inp,states,z)
        pulse()
        if cp.any(bad).item():
            raise ValueError('Catalogue mismatch or non-cemented source')
        return states

    def evaluate(self,states):
        b=len(states)
        if b%self.batch:
            raise ValueError('Interleaved state groups expected')
        K=self.K
        env=cp.zeros((b,self.env_size))
        refs=cp.empty((b,12,6))
        waves=cp.empty((b,12,self.np,2))
        E=cp.empty((b,12))
        pairs=cp.empty((b,24,2,self.nq,2))
        blend=cp.empty((b,24))
        c=cp.empty((b,NC))
        q=cp.empty((b,NY))
        residual=cp.empty((b,self.nr))
        aligned=cp.empty((b,8))
        K('launch',(b,13),self.wt,states,self.xy,env,refs,waves)
        K('geom',(b,),1,states,env,c,q)
        K('energy',(b,12),self.wt,self.ops,self.mass,waves,E)
        K('pairs',(b,24),self.wt,self.ops,self.mass,waves,E,refs,pairs,blend,env)
        K('residual',(b,8),self.wt,pairs,blend,residual,q,aligned,env)
        K('finalize',(b,),1,E,aligned,env,q)
        self.observations=cp.empty((b,len(OBS)))
        K('S6merit',(b,),1,states,env,refs,self.plans,b//self.batch,
          residual,q,self.observations,self.counts)
        return residual,c,q

    def inspect(self,x):
        r,_,q=self.evaluate(x)
        check=cp.empty((len(x),2))
        self.K('rescheck',(len(x),),256,r,q,check)
        pulse()
        record=dict(quality=dumpq(q),observations=self.observations.get().tolist(),
                    residual_identity=check.get().tolist())
        return record,self.observations,q

    def calibrate(self,x,eps):
        ref,base,q=self.inspect(x)
        if cp.any(q[:,11]!=0.).item():
            raise ValueError('Untraceable seed or unexpected pupil orientation')
        b=len(x)
        v=cp.empty((4*b,NV))
        self.K('S6vary',(b,),4,x,v,eps)
        _,_,q=self.evaluate(v)
        report=cp.empty((b,len(TERMS),4))
        self.K('S6diff',(b,),32,self.observations,q,eps,report)
        pulse(force=True)
        ref.update(difference_fields='central_h central_half_h absolute_delta bad_flags_sum'.split(),
                   differences=report.get().tolist(),counts=self.counts.get().tolist())
        return ref,base


def destination(out,arm):
    return Path(out).with_suffix('.'+arm+'.json')


def main(a):
    files=[Path(a.out)]+[destination(a.out,k) for k in a.arms]
    if len(set(files))!=len(files) or any(p.exists() for p in files):
        raise FileExistsError('Use a new run stem and distinct arms')
    # One route per input, or several routes for the same state. No merit
    # filtering, numerical ranking or optical calculations on the host.
    if len(a.source)==1:
        cases=[(a.source[0],k) for k in a.branch]
    elif len(a.branch)==1:
        cases=[(k,a.branch[0]) for k in a.source]
    elif len(a.branch)==len(a.source):
        cases=list(zip(a.source,a.branch))
    else:
        raise ValueError('Use one route per input')
    b=len(cases)
    if not 1<=b<=8:
        raise ValueError('1 to 8 paired starts per invocation')
    src=[getstate(k) for k,_ in cases]
    for s in src:
        if (s.get('air34') or s.get('stop_surface',5)!=5 or not s.get('physical_stop',True)
                or s.get('material_relaxation') or len(s['glass'])!=8 or None in s['glass']
                or s['glass'][2]==s['glass'][3]):
            raise ValueError('Expected real 8-glass E3/E4 contact stop')
    start=time.monotonic()
    doc=dict(settings=vars(a),device=ident(),cases=cases,official=False,
             score_type='W6 compressed 256-pupil proxy. GPU independent audit required.',
             terms=TERMS,observation_fields=OBS,history_fields=HISTORY,count_fields=COUNTS,
             target_fields='goal scale shifted_hinge_offset multiplier'.split(),
             residual_fields=['squared_norm','squared_norm_minus_merit'],
             stages_are_diagnostic=True,arms=[])
    print('W6 structural pupil search',doc,flush=True)
    eng=Structure(b,tuple(a.order),a.rim)
    x0=eng.initial(src)
    routes=cp.asarray([BRANCHES.index(k) for _,k in cases],cp.int32)
    doc['start'],base=eng.calibrate(x0,a.delta)
    doc['setup_wall_s']=time.monotonic()-start
    print('start',doc['start']['quality'],flush=True)
    save(a.out,doc)
    if a.check_only:
        return
    for arm in a.arms:
        t=time.monotonic()
        x=x0.copy()
        eng.plans.fill(0.)
        eng.counts.fill(0.)
        result=dict(arm=arm,stages=[])
        doc['arms'].append(result)
        for stage in range(1,a.stages+1):
            eng.K('S6target',(b,),32,base,routes,ARMS.index(arm),stage,a.stages,a.push,eng.plans)
            eng.K('setguide',(1,),1,a.guide)
            best,bq,log=eng.epoch(x,a.steps,a.limit,a.ridge,1.e-10)
            aug,obs,q=eng.inspect(x)
            targets=eng.plans.copy()
            eng.K('S6update',(b,),32,eng.plans,obs,q)
            nextplan=eng.plans
            eng.plans=cp.zeros_like(nextplan)
            eng.K('setguide',(1,),1,0)
            free,_,_=eng.inspect(x)
            eng.plans=nextplan
            row=dict(stage=stage,targets=targets.get().tolist(),augmented=aug,
                     ordinary=free,history=log.get().tolist(),
                     states=[get(z) for z in x])
            result['stages'].append(row)
            result['counts']=eng.counts.get().tolist()
            result['wall_s']=time.monotonic()-t
            save(a.out,doc)
            print('stage',arm,stage,[(z['proxy'],z['slack']) for z in free['quality']],
                  [r[:5] for r in free['observations']],flush=True)
        # Release the entire continuation. Both guides and all added
        # residuals are identically zero over every final stencil and trial.
        eng.plans.fill(0.)
        eng.K('setguide',(1,),1,0)
        best,bq,history=eng.epoch(x,a.polish,.42,1.e-7,1.e-13)
        result.update(eng.report(x,best,bq,history))
        for i,row in enumerate(result['rows']):
            row.update(input=cases[i][0],branch=cases[i][1],glass=src[i]['glass'])
        result['best_check'],_,_=eng.inspect(best)
        w=result['winner']
        if w!=-1:
            lead=result['rows'][w]
            dest=destination(a.out,arm)
            if dest.exists():
                raise FileExistsError(dest)
            save(dest,dict(lead['best'],glass=lead['glass'],source=a.out,arm=arm,
                      quality=lead['feasible_quality'],official=False,
                      air34=False,physical_stop=True,stop_surface=5))
            result['candidate']=str(dest)
        result['counts']=eng.counts.get().tolist()
        result['wall_s']=time.monotonic()-t
        doc['wall_s']=time.monotonic()-start
        save(a.out,doc)
        print('end',arm,w,[z['feasible_quality']['proxy'] for z in result['rows']],
              result['counts'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',nargs='+',default=['runs/w6margin2.best.json'])
    p.add_argument('--branch',nargs='+',choices=BRANCHES,default=['both'])
    p.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS))
    p.add_argument('--order',type=int,nargs=4,default=[7,9,6,8])
    p.add_argument('--rim',type=int,default=16)
    p.add_argument('--stages',type=int,default=5)
    p.add_argument('--steps',type=int,default=5)
    p.add_argument('--polish',type=int,default=32)
    p.add_argument('--push',type=float,default=.016)
    p.add_argument('--guide',type=int,choices=[0,1,2],default=0)
    p.add_argument('--limit',type=float,default=.65)
    p.add_argument('--ridge',type=float,default=3.e-7)
    p.add_argument('--delta',type=float,default=2.e-5)
    p.add_argument('--check-only',action='store_true')
    p.add_argument('--out',required=True)
    a=p.parse_args()
    if (a.stages<3 or min(a.steps,a.polish,a.rim)<1 or min(a.order)<2 or
        not (a.push>0 and a.delta>0 and a.limit>0 and a.ridge>0)):
        raise ValueError('Check grid, stage count and step settings')
    main(a)
