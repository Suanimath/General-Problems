"""Paired CPU-time ablation for the Optiland doublet, with optical counters.

Each arm has an independent process-CPU clock, a common candidate universe
and the same FP64 local worker. Generation, fitting, constraints, guard rays,
abandoned trials and extra GC audit traces are charged. The unchanged SciPy
GlassExpert replay is separate. Here only its local optimization is replaced.
"""
from collections import Counter
import functools, hashlib, json, os, sys, time, traceback
from pathlib import Path
import numpy as np
from scipy.optimize import OptimizeResult
from r2_extended import extend
extend()
from base import load,names,V,G
import d5gc_meter as mt
from d5gc_source import short,digest
from d5gc_expert import GlassExpert, Problem, simple, source_catalog, OptimizerGeneric
from d5gc_proposals import workspace,add_gc,pools,candidates,shortlist,structural
from d5gc_chart import key_data
import d5gc_block as joint
import d5gc_tensor as tensor
import d5gc_crossmap as cross

# mode, expert selection, seed type. First 8 rows form a 2 x 2 x 2 design.
ARMS={
  'T':('trad',0,'raw'),'B':('buch',0,'raw'),
  'TE':('trad',1,'raw'),'BE':('buch',1,'raw'),
  'TD':('trad',0,'gc'),'BD':('buch',0,'gc'),
  'TED':('trad',1,'gc'),'BED':('buch',1,'gc'),
  'R':('shuffle',0,'raw'),'A':('angle',0,'raw'),'A0':('angle574',0,'raw'),
  'E':('ge',1,'raw'),'D':('shuffle',0,'gc'),'ED':('ge',1,'gc'),
  'ES':('ge',3,'raw'),
  'BM':('buch',0,'dline'),'PD':('projected',0,'gc'),
  'S':('thin',0,'raw'),'SD':('thin',0,'gc'),
  'J':('joint',0,'linear'),'JD':('joint',0,'sweep'),
  'JE':('joint',2,'linear'),'JED':('joint',2,'sweep'),
  'KD':('joint',0,'contact'),'KED':('joint',2,'contact'),
  'LD':('joint',0,'factor'),'LED':('joint',2,'factor')}
MAIN_ARMS=list(ARMS)
ARMS.update({
  'X':('snell',0,'linear'),'XD':('snell',0,'gc'),
  'XX':('mixed',0,'linear'),'XXD':('mixed',0,'gc'),
  'XXE':('mixed',4,'linear'),'XXED':('mixed',4,'gc')})
KEYS=['r3fit90172','r3fit90103','d5_bestApex']
PLAN=[(3,4,18,4.e-6,1.35,.025,.45,1),(5,6,16,1.e-6,8.,.006,.35,1),
      (6,9,20,1.e-6,92.,.0012,.3,1)]
FINAL=(6,9,1.e-6,92.)
class Cut(Exception):pass
def stat():
    return time.process_time_ns()

class Arm:
    def __init__(self,key,seed,arm,ids,ndvd,size,cap):
        self.key=key;self.seed=int(seed);self.arm=arm
        self.ids=ids;self.ndvd=ndvd;self.size=size
        self.cap_ns=round(cap*1.e9);self.work=Counter();self.phase=Counter()
        self.archives={};self.records=[];self.designs=[];self.winners={}
        self.chooser,self.ge,self.geometry=ARMS[arm]
        self.probe=self.chooser in ('snell','mixed')
        self.new_gc_rays=0
    def begin(self):
        import audit
        audit.pupil.cache_clear()
        mt.glass.cache_clear()
        mt.read(True);self.wall=time.monotonic_ns();self.start=stat()
        t=workspace(self.key);t['key']=self.key
        self.anchor=t['i'];self.x0=t['x'];self.s=t['s']
        self.base_time=stat()-self.start
        if self.chooser=='joint':
            t0=stat()
            t,self.new_gc_rays=joint.load_frame(t)
            self.work.update(algebraic_jacobians=1,model_evaluations=7)
            self.phase['gc_target']+=stat()-t0
        elif self.geometry=='gc':
            t0=stat();t,self.new_gc_rays=add_gc(t);self.phase['gc_target']+=stat()-t0
        self.t=t
        t0=stat()
        self.groups=pools(self.ids,self.anchor,self.seed,self.size)
        self.hash=digest(b''.join(v.tobytes() for v in self.groups))
        self.phase['pools']+=stat()-t0
        self.P=None
        if self.chooser!='ge':
            t0=stat()
            if self.probe:
                cr=cross.prepare(self.t,self.groups,self.chooser=='mixed')
                pair,geom,price,meta=cross.ranking(cr,limit=384)
                self.archives['measured']=meta
                self.work['initial_pairs']=meta['legal']
                self.work['model_evaluations']+=meta['corrected']
                self.work['probe_jacobians']+=1
                self.P=pair
                self.prepared={tuple(p):z for p,z in zip(pair,geom)}
                self.prepared.setdefault(tuple(self.anchor),self.x0)
            elif self.chooser=='joint'and self.geometry=='factor':
                pair,score,aux=tensor.radial_ranking(self.t,*self.groups,limit=384)
                self.archives['rank26']=aux
                self.work['initial_pairs']=aux['legal']
                price=joint.regression(self.t,pair,True)[0]
                self.P=pair[np.argsort(price,kind='stable')]
                self.work['model_evaluations']+=aux['front']+aux['rear']+4*len(pair)
            elif self.chooser=='joint':
                use_prior=self.geometry=='contact'
                pair=candidates(self.t,self.groups,self.seed,'trad'if use_prior else 'shuffle')
                self.work['initial_pairs']=len(pair)
                if use_prior:pair=pair[:max(384,len(pair)//8)]
                self.P,num=joint.ranking(self.t,pair)
                self.work['model_evaluations']+=num
            else:self.P=candidates(self.t,self.groups,self.seed,self.chooser)
            self.phase['ranking']+=stat()-t0
            self.work['ranked_pairs']=len(self.P)
        if self.ge in (2,4):
            t0=stat()
            if self.ge==4:
                self.pairs,pos,ratio=cross.block(cr,self.P)
                self.work['model_evaluations']+=len(self.pairs)
            else:
                self.pairs,pos,ratio=joint.block(self.t,self.P)
                self.work['model_evaluations']+=4*len(self.pairs)
            self.nd2={joint.name(p):tuple(y)for p,y in zip(self.pairs,pos)}
            self.archives['map_variance']=ratio
            self.phase['selection']+=stat()-t0
        elif self.ge:
            t0=stat()
            self.pick=shortlist(self.P,self.groups,self.anchor)
            self.phase['selection']+=stat()-t0
        self.ceiling=len(self.groups[0])*len(self.groups[1])
        self.ranked_ns=stat()-self.start
        self.check()
    def check(self):
        if stat()-self.start>self.cap_ns:raise Cut()
    def counts(self):
        a=mt.read()
        if self.probe:
            for suffix in ('started','finished'):
                a['jacobians_'+suffix]+=self.work['probe_jacobians']
        if self.ge==3:
            n=self.work['scipy_evaluations']
            a['jacobians_started']+=n//8+int(n%8>=2)
            a['jacobians_finished']+=n//8
            a['opt_calls']+=self.work['scipy_locals']
        a['gc_rays']=self.new_gc_rays
        a['total_rays']=a['rays_started']+self.new_gc_rays
        return a
    def build(self,P):
        if self.geometry=='raw':return [() for p in P]
        t=stat()
        if self.chooser=='joint'or self.probe:
            if self.probe:
                z=np.array([self.prepared[tuple(p)] for p in P])
            else:
                z=joint.seed(self.t,P)
                self.work['model_evaluations']+=4*len(P)
            if self.geometry=='linear':
                batch=[[(5,x.copy())]for x in z]
            else:
                batch,stats=structural(self.t,P,'gc',z);self.work.update(stats)
        else:
            batch,stats=structural(self.t,P,self.geometry);self.work.update(stats)
        self.phase['inverse']+=stat()-t
        self.check()
        return batch
    def initial(self,base,p,batch):
        if not batch:return base.copy(),0
        t=stat()
        x=base;code=0;best=np.inf
        for k,z in [(0,base),*batch]:
            rc,b=mt.call(z,p,self.s,2,4,0.,.65)
            self.work['proposal_screens']+=1
            if rc==1 and b[28]<best:best=b[28];x=z;code=k
            elif rc<0:self.work['proposal_ray_fail']+=1
        self.phase['screen']+=stat()-t
        self.check()
        return x.copy(),code
    def trial(self,base,p,batch=None):
        self.check()
        p=tuple(map(int,p))
        self.work['trial_starts']+=1
        if batch is None:
            batch=self.build(np.asarray(p,dtype=int)[None])[0]
        x,code=self.initial(base,p,batch)
        self.work['seed_code_'+str(code)]+=1
        before=stat()
        merit=1.e20;err=False
        for params in PLAN:
            value,rec=mt.fit(x,p,self.s,*params)
            if not (value<1.e10 and np.isfinite(value)):
                err=True;break
            merit=value
            self.check()
        self.phase['local']+=stat()-before
        self.check()
        if err:
            self.work['failed_fit']+=1
            self.record(p,x,code,1.e10,None,False,None)
            return np.array(base),1.e10
        return self.confirm(p,x,code,merit)
    def confirm(self,p,x,code,merit):
        before=stat()
        rc,b=mt.call(x,p,self.s,16,64,full=True)
        self.work['full_checks']+=1
        valid=bool(rc==1 and b[27]>=0.)
        score=float(b[26]) if rc==1 else None
        if rc<0:self.work['failed_full']+=1
        tag='same' if p==tuple(self.anchor)else 'new'
        best=self.winners.get(tag)
        dense=None
        if valid and (best is None or score<best['score']):
            y=x.copy();y[6]=10*b[21]
            rc2,b2=mt.call(y,p,self.s,32,128,full=True,fixed=True)
            self.work['dense_checks']+=1
            if rc2==1 and b2[27]>=0.:
                dense=dict(score=score,dense=float(b2[26]),z=y,i=list(p),ids=[names[k]for k in p],
                        s=self.s,guard=float(b[27]),guard_dense=float(b2[27]),f=float(b[9]),fc=float(b[10]),
                        code=code,trial=len(self.records))
            else:self.work['failed_dense']+=1
        self.phase['confirmation']+=stat()-before
        self.check()
        self.record(p,x,code,merit,score,valid,dense)
        return x,float(merit)
    def original_hook(self,event,problem):
        if event=='check':
            self.check()
            if sys._getframe(2).f_code is OptimizerGeneric._fun.__code__:
                self.work['scipy_evaluations']+=1
            return
        assert event=='trial'
        opt=problem.history[-1];x=problem.z.copy();p=tuple(map(int,problem.i))
        self.work['trial_starts']+=1
        self.work['scipy_locals']+=1
        self.work['scipy_fev_completed']+=opt['nfev']
        self.work['scipy_njev_completed']+=opt['njev']
        assert opt['nfev']==8*opt['njev']
        assert self.work['scipy_fev_completed']==self.work['scipy_evaluations']
        if not opt['merit']<1.e10:
            self.work['failed_fit']+=1
            self.record(p,x,0,1.e10,None,False,None)
        else:self.confirm(p,x,0,opt['merit'])
    def record(self,p,x,code,merit,score,valid,dense):
        now=stat()-self.start
        if now>self.cap_ns:raise Cut()
        row=self.counts()
        now=stat()-self.start
        if now>self.cap_ns:raise Cut()
        if dense:
            dense['cpu_s']=1.e-9*now
            self.winners['same'if p==tuple(self.anchor)else 'new']=dense
        self.work['completed']+=1
        self.work['valid16']+=int(valid)
        self.records.append([*p,code,merit,np.nan if score is None else score,int(valid),now,
              row['trace_calls'],row['total_rays'],row['rays_finished']+self.new_gc_rays,row['jacobians_started'],
              int(dense is not None),np.nan if dense is None else dense['dense']])
        self.designs.append(x.copy())
    def paired(self):
        block=24
        for j in range(0,len(self.P),block):
            self.check()
            pairs=self.P[j:j+block]
            planned=self.build(pairs)
            for p,batch in zip(pairs,planned):self.trial(self.x0,p,batch)
        return 'exhausted'
    def expert(self):
        b=self.x0.copy();i=self.anchor.copy()
        # Keep the same original global and local order in each pass. The
        # successive pool sizes use additional budget only after a full pass.
        largest=(len(self.pairs)if self.ge in (2,4) else min(len(x)for x in self.pick))-1
        nn=min(7,largest);assert nn>=2
        while True:
            self.check()
            if self.ge in (2,4):
                ids=np.concatenate(self.groups)
                problem=joint.PairProblem(b,i,self.s,ids,FINAL,self.pairs)
            else:
                ids=np.concatenate(self.pick)
                problem=Problem(b,i,self.s,ids,FINAL,self.original_hook if self.ge==3 else None)
                for v,subset in zip(problem.glasses,self.pick):
                    v.glass_selection=[short(j) for j in subset]
            if self.ge==3:selector=GlassExpert(problem)
            else:
                selector=Matched(problem)
                selector.arm=self
            # Exactly the name-resolved pinned catalog entries. Parsing YAML
            # is a common setup cost measured separately, not a free ranking.
            selector._nd_vd_cache=self.nd2.copy()if self.ge in (2,4) else {short(j):self.ndvd[short(j)]for j in ids}
            try:selector.run(num_neighbours=nn,disp=False,verbose=False)
            except ValueError as exc:
                if 'empty sequence'not in str(exc)and 'zero-size array'not in str(exc):raise
                self.work['failed_clusters']+=1
                self.archives['cluster_error_'+str(nn)]=str(exc)
                if nn<3 or self.work['failed_clusters']>=3:return 'cluster_failure'
                largest=nn-1;nn=largest
                continue
            self.work['expert_passes']+=1
            b=problem.z.copy();i=problem.i.copy()
            self.archives[str(nn)]=dict(x=b,i=i,ids=[names[j]for j in i])
            if nn==largest:return 'exhausted'
            nn=min(largest,2*nn)
    def execute(self):
        try:
            self.begin()
            end=self.expert() if self.ge else self.paired()
        except Cut:end='time_cap'
        spent=stat()-self.start;wall=time.monotonic_ns()-self.wall
        counts=self.counts()
        x=np.asarray(self.records,float).reshape(-1,13)
        z=np.asarray(self.designs,float).reshape(-1,9)
        if len(x):assert np.all(np.diff(x[:,6])>=0.) and x[-1,6]<=self.cap_ns
        detail=dict(arm=self.arm,key=self.key,seed=self.seed,method=ARMS[self.arm],
         universe_hash=self.hash,universe_pairs=self.ceiling,glass_counts=list(map(len,self.groups)),
         cpu_s=spent*1.e-9,wall_s=wall*1.e-9,cap_s=self.cap_ns*1.e-9,
         decision_s=0. if not len(x)else x[-1,6]*1.e-9,ranked_s=self.ranked_ns/1.e9,
         excluded_overrun_s=max(0.,(spent-self.cap_ns)/1.e9),end=end,work=dict(self.work),
         unique_completed=len(np.unique(x[:,:2],axis=0)),counts=counts,phase_s={k:v/1.e9 for k,v in self.phase.items()},
         base_s=self.base_time/1.e9,greedy_endpoints=self.archives,winners=self.winners)
        return detail,x,z

class Matched(GlassExpert):
    """Only continuous fitness and, in D arms, initial proposals differ."""
    def optimize(self,**kwargs):
        p=self.problem
        z,merit=self.arm.trial(p.z,p.i)
        values=z[p.coords]/p.scale[p.coords]
        for v,val in zip(p.continuous,values):v.update(val)
        p.update_optics()
        return OptimizeResult(x=values,fun=merit)


def check_runtime():
    import challenge_evaluator
    from d5_sagcoma import root_kernel
    assert os.environ['DEVICE_RMS']=='cpu'
    assert len(os.sched_getaffinity(0))==1
    assert all(os.environ[k]=='1'for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'])
    engine=challenge_evaluator.engine_provenance()
    assert not engine['mismatch'],engine
    boot=time.process_time()
    mt.kernel();root_kernel(5,False)
    for n,m,full in [(2,4,False),(16,64,True),(32,128,True),*[(p[0],p[1],False)for p in PLAN]]:
        mt.grid(n,m,full)
    mt.read(True)
    return engine,time.process_time()-boot
def inputs():
    files=['d5gc_match.py','d5gc_crossmap.py','d5gc_meter.py','d5gc_proposals.py','d5gc_expert.py','d5gc_source.py',
      'd5gc_tensor.py','d5gc_block.py','d5gc_energy.py','d5gc_buch.py','d5gc_thin.py','d5gc_chart.py','d5gc_target.py','d5gc_budget.py','d4_native.cpp','d4_native.py',
      'base.py','audit.py','d5_sagcoma.py','d5_sagroots.h','d5_quartic.h','d5_chord.py',
      'glass.json','excluded.json','runs/d5gc_source.json','runs/r2_qualify.json','r2_extended.py']
    files+=[f'models/{k}{end}'for k in KEYS for end in ('.json','.report.json')]
    return {f:digest(Path(f).read_bytes())for f in files}
def emit(x):return json.dumps(x,allow_nan=False,default=simple,indent=1)
def save(fp,doc):
    tmp=fp.with_suffix('.tmp')
    tmp.write_text(emit(doc)+'\n');tmp.replace(fp)
def execute(tag='d5gc_pilot',keys='r3fit90172',seeds='89393',arms='all',size='64',cap='.35'):
    assert tag.startswith('d5gc_')
    engine,boot=check_runtime()
    t=time.process_time()
    ids,ndvd=source_catalog()
    parse=time.process_time()-t
    keys=KEYS if keys=='all'else keys.split(',')
    seeds=[int(s)for s in seeds.split(',')]
    arms=MAIN_ARMS if arms=='all'else arms.split(',')
    size=int(size);cap=float(cap)
    assert len(set(arms))==len(arms)and all(a in ARMS for a in arms)
    assert len(set(keys))==len(keys)and all(k in KEYS for k in keys)
    folder=Path('runs/'+tag+'_parts');folder.mkdir(exist_ok=True)
    fp=folder/'config.json'
    model=next(l.split(':')[-1].strip()for l in Path('/proc/cpuinfo').read_text().splitlines()if l.startswith('model name'))
    cfg=dict(tag=tag,hardware=model,affinity=list(os.sched_getaffinity(0)),engine=engine,inputs=inputs(),
      keys=keys,seeds=seeds,arms=arms,size=size,seconds=cap,objective=FINAL,plan=PLAN,catalog=len(ids),
      columns=['i0','i1','code','penalized','score16','valid16','cpu_ns','trace_calls','total_rays',
               'rays_finished','jacobians_started','selected32','score32_if_selected'])
    if not fp.exists():save(fp,cfg)
    else:assert json.loads(fp.read_bytes())==json.loads(emit(cfg))
    t0=time.monotonic();history=[]
    for j,key in enumerate(keys):
        for seed in seeds:
            rng=np.random.default_rng(seed+3729*j)
            random_order=rng.permutation(arms).tolist()
            hashes=set()
            for a in random_order:
                path=folder/('%s_%d_%s.npz'%(key,seed,a))
                if path.exists():
                    with np.load(path)as data:r=json.loads(str(data['log']))
                else:
                    r,records,designs=Arm(key,seed,a,ids,ndvd,size,cap).execute()
                    assert len(records)==len(designs)
                    tmp=path.with_suffix('.tmp.npz')
                    np.savez_compressed(tmp,log=emit(r),records=records,z=designs)
                    tmp.replace(path)
                assert r['arm']==a and r['key']==key and seed==r['seed']
                hashes.add(r['universe_hash'])
                r['sha256']=digest(path.read_bytes())
                history.append(r)
                d=r['winners'].get('new',{})
                print(key,seed,a,'trials',r['work'].get('completed',0),'valid',r['work'].get('valid16',0),
                     'rays',r['counts']['total_rays'],'new',d.get('score'), d.get('ids'),r['end'],round(r['cpu_s'],4),flush=True)
            assert len(hashes)==1
    save(Path('runs/'+tag+'.json'),dict(config=cfg,rows=history,common_compile_grid_s=boot,
          common_catalog_read_s=parse,wall_s_this_invocation=time.monotonic()-t0))
if __name__=='__main__':execute(*sys.argv[1:])
