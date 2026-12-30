"""Finite-pupil field compression: exact differential rays and a matched
constrained continuation. All quantities evaluated in CUDA double precision.
"""
from pathlib import Path
import argparse,time
from w6opt import Solver
from w6gpu import cp,get,upload,ident,pulse,save,getstate,NV,NZ,NC
from w6guide import dumpq
from w6blank import controls,adapt
from w6negative import unsigned
FIELDS=('Y dY distortion d_distortion T S entrance_T slope_gain entrance_S height_gain '
        'chief_T error_T chief_S error_S endpoint_T eikonal_T dwave angular_residual '
        'Tinput Sinput in_chief in_upper in_lower intersection_error derivative_Y_error '
        'derivative_upper_error derivative_lower_error wave_error').split()
ROUTES=['entrance','slope','span','sagittal','slope_ratio','entrance_ratio','area','product','mapping']
def patch(src,mode):
    target='double &minstep,int &reps){'
    if src.count(target)!=1 or src.count('minstep=walk;')!=1:raise RuntimeError('launch contract')
    s=src.replace(target,'double &minstep,int &reps,double*wi=nullptr){').replace(
        'minstep=walk;','minstep=walk;if(wi){wi[0]=x0;wi[1]=y0;}')
    s=unsigned(s)
    return adapt(s,controls(mode)) if mode!='original' else s
def host(v):return v.get().tolist()
class Field(Solver):
    def __init__(self,a):
        super().__init__(tuple(a.order),a.rim,guide=True,
         extra=('../o6disp.cuh','w6field.cuh'),adapt=lambda src:patch(src,a.profile))
        self.stats=cp.zeros(3,cp.uint64)
        self.target=None
        self.K('setguide',(1,),1,0)
    def observe(self,x,h=0.,compact=True):
        size=2 if compact else 12
        b=len(x);v=cp.zeros((b,size,len(FIELDS)));bad=cp.zeros(b,cp.int32)
        self.K('wfObserve',((size*b+31)//32,),32,x,b,h,int(compact),v,bad,self.stats)
        return v,bad
    def evaluate(self,x):
        r,c,q=super().evaluate(x)
        if self.target is not None:
            v,bad=self.observe(x)
            self.K('wfGuide',(len(x),),1,v,bad,self.target,len(x)//len(self.target),c,q)
        return r,c,q
    def check(self,x,h):
        v,bad=self.observe(x,h,False)
        _,_,q=self.evaluate(x)
        diff=cp.abs(v[:,:,[17,23,24,25,26,27]])
        err=cp.max(diff,axis=(0,1))
        tol=upload([2.e-9,1.e-9,2.e-6,3.e-7,3.e-7,2.e-6])
        ok=(cp.all(err<tol)&cp.all(bad==0)&cp.all(q[:,11]==0)).item()
        pulse(force=True)
        return dict(passed=bool(ok),failed=host(bad),check=host(err),angles=host(v),quality=dumpq(q))
    def search(self,seed,keys,levels,a):
        x=cp.repeat(seed,len(keys),axis=0)
        target=cp.empty((len(x),3));route=cp.asarray(keys,cp.int32)
        levels=upload(levels)
        base,failed=self.observe(x)
        if cp.any(failed).item():raise RuntimeError('invalid anchor')
        stages=[]
        for step in range(1,a.stages+1):
            self.K('wfTarget',(len(x),),1,base,len(x),route,levels,len(levels),a.stages,step,target)
            self.target=target
            _,_,log=self.epoch(x,a.steps,a.limit,a.ridge,1.e-11)
            v,bad=self.observe(x)
            _,c,q=self.evaluate(x)
            stages.append(dict(target=host(target),observation=host(v),fail=host(bad),
                quality=dumpq(q),surplus=host(c[:,1]),last=host(log[-1])))
            print('stage',step,host(c[:,1]),host(q[:,8]),flush=True)
        self.target=None
        best,bq,h=self.epoch(x,a.polish,.35,5.e-8,1.e-13)
        report=self.report(x,best,bq,h)
        for row in report['rows']:row['last_step']=row.pop('history')[-1]
        v,bad=self.observe(best)
        report.update(stages=stages,best_observation=host(v),fail=host(bad),route=keys,change=get(levels))
        print('result',host(bq[:,8]),host(bq[:,10]),report['winner'],flush=True)
        return report
def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    t0=time.monotonic()
    en=Field(a)
    src=[getstate(k) for k in a.sources]
    s,_=en.init(src)
    doc=dict(device=ident(),params=vars(a),columns=FIELDS,official=False,
       grid='F,d,C for each of 0,10,20,30 degrees. Pressures use d at 20,30.',
       additional_trace_counts='requested aiming_passes failures',routes=ROUTES,checks=[],results=[])
    print('W6 fields',doc,flush=True)
    for h in a.delta:
        chk=en.check(s,h)
        print('identity',h,chk['check'],chk['failed'],flush=True)
        for source,q in zip(a.sources,chk['angles']):
            print('factors',source,q[10][:18],flush=True)
        doc['checks'].append(chk);doc.update(wall=time.monotonic()-t0,overhead=host(en.stats))
        save(a.out,doc)
        if not chk['passed']:raise ValueError('finite-difference or conservation check')
    if a.inspect:return
    for u,v in enumerate(src):
        if not v.get('glass') or None in v['glass'] or v.get('air34') or v.get('material_relaxation'):
            raise ValueError('expected the nominal physical glass chart')
        jobs=[(mode,level) for mode in a.routes for level in a.levels]
        for i in range(0,len(jobs),a.batch):
            keys=jobs[i:i+a.batch]
            code=[route for k,_ in keys for route in (-1,ROUTES.index(k))]
            rates=[level for _,level in keys for arm in range(2)]
            start=time.monotonic()
            outcome=en.search(s[u:u+1],code,rates,a)
            outcome.update(pairs=keys,source=a.sources[u],wall=time.monotonic()-start)
            w=outcome['winner']
            if w>=0:
                path=Path(a.out).with_suffix('.s'+str(u)+'p'+str(i)+'.json')
                best=outcome['rows'][w]
                save(path,dict(best['best'],glass=v['glass'],air34=False,physical_stop=True,stop_surface=5,
                   quality=best['feasible_quality'],source=a.out))
            doc['results'].append(outcome)
            doc.update(wall=time.monotonic()-t0,overhead=host(en.stats))
            save(a.out,doc)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--sources',nargs='+',default=['runs/w6blank2.best.json'])
    p.add_argument('--profile',choices=['original','fine','trim','wide'],default='fine')
    p.add_argument('--delta',type=float,nargs='+',default=[.002,.0005])
    p.add_argument('--order',nargs=4,type=int,default=[7,9,6,8])
    p.add_argument('--rim',type=int,default=16)
    p.add_argument('--inspect',action='store_true')
    p.add_argument('--routes',choices=ROUTES,nargs='+',default=['entrance','slope','span','slope_ratio'])
    p.add_argument('--levels',nargs='+',type=float,default=[.005,.025])
    p.add_argument('--steps',type=int,default=7)
    p.add_argument('--stages',type=int,default=3)
    p.add_argument('--polish',type=int,default=32)
    p.add_argument('--limit',type=float,default=.35)
    p.add_argument('--ridge',type=float,default=1.e-7)
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--out',required=True)
    main(p.parse_args())
