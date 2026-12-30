"""Catalogue sweep at exact axial transfer and Petzval sum.
The closed form only describes the positive-height branch. GPUQ CUDA only.
"""
import argparse,json
from pathlib import Path
from functools import lru_cache
from d6split import Split,background,section,EXTRA_FLAGS
import d6gpu as d
from d6gpu import cp,launch,run,pulse,host,ident,alloc
from d6gpu_atlas import CLOCK,finish,PLAN
COUNTS='ordered_pairs positive_solution two_solutions roots restored anchor_roots thick probe_rays transmitted crown_first second_root longitudinal_01 distinct_positions different_ranker_root'.split()
STATS='finite matrix abcd_error petzval_error focus_F_minus_C root roots crown_first rays min_minus_target'.split()
@lru_cache(None)
def lib():
    sign=Path('d6sign.cu').read_text()
    a=Path('d6gpu_atlas.cu').read_text()
    code=background()+'\n'+Path('../o6height.cuh').read_text()
    code+='\n#define FDEV __device__ __noinline__\n'
    code+='__device__ double pow2sg(double x){return x*x;}\n'
    code+=section(sign,'FDEV double screen6sg','__device__ double hseq6')
    code+='\n'+Path('d6height.cu').read_text()
    code+='\n'+a[a.index('extern "C" __global__ void atlas_finish'):]
    return cp.RawModule(code=code,backend='nvrtc',options=EXTRA_FLAGS)
class Modules:
    @staticmethod
    def get_function(key):
        if key.endswith('DH') or key=='atlas_finish':return lib().get_function(key)
        return Split.get_function(key)

def runjob(a,variant=None):
    if not a.name.startswith('d6gpu') or '/' in a.name:raise ValueError(a.name)
    path=Path('runs')/(a.name+'.json')
    if path.exists():raise FileExistsError(path)
    L=a.pairs
    d.module=Modules if variant is None else variant
    doc=dict(start=CLOCK(),settings=vars(a),device=ident(),official=False,anchors=d.ANCHORS,cohorts=[],
             stages=[],counts=COUNTS,fields=STATS,groups='anchor, physical or reduced, matrix or finite',
             calibration='Z P minimum monotone_minimum height_check recovery_curvature roots efl'.split())
    if variant is not None:doc.update(variant.experiment)
    print('D6 optical inversion',doc,flush=True)
    names,cat,blocked,x,g,ids,sl,state,ref=d.inputs()
    doc['control']=d.archive_replay(g,sl,ref)
    fp=path.with_suffix('.partial')
    def checkpt():
        fp.write_text(json.dumps(doc,allow_nan=False)+'\n')
    n=len(cat)
    ok=alloc(n);cnt=cp.zeros(1,cp.int32)
    run('unique6',n,128,cat,n,blocked,ok,cnt)
    chart=cp.empty((2,32))
    calib=cp.zeros((2,8));bad=cp.zeros(1,cp.int32)
    launch('referenceDH',(2,),1,state,g,chart,calib,bad)
    pulse(force=True)
    doc.update(unique=host(cnt),recovery=host(calib),calibration_failures=host(bad))
    print('anchor checks',doc['recovery'],doc['calibration_failures'],flush=True)
    checkpt()
    if bad.get().item():raise RuntimeError('height recovery failed')
    if a.check:return
    X=cp.empty((8*L,9));G=cp.empty((8*L,6))
    I=alloc((8*L,2));S=alloc(8*L)
    counters=cp.zeros((4,len(COUNTS)),cp.int32)
    rec=cp.empty((8*L,len(STATS)))
    cost=cp.empty((2,n*n));roots=alloc((2,n*n))
    survey=getattr(a,'survey',False)
    loop=a.only if survey and getattr(a,'only',None) else range(4)
    packed_run=variant is not None and getattr(variant,'prepack',False)
    n_work=n*n
    extras=()
    if packed_run:
        parts=(n*n+511)//512
        tickets=alloc(n*n)
        partial=alloc(parts+1)
        run('ticketDH',n*n,128,n,ok,roots)
        run('intervalsDH',parts,128,n*n,roots,partial)
        launch('prefixDH',(1,),1,parts,partial)
        run('compactDH',parts,128,n*n,roots,partial,tickets)
        roots.fill(-1)
        cost.fill(1.e60)
        pulse()
        n_work=int(partial[-1].item())
        if n_work<=0:raise ValueError('zero catalogue sample')
        print('scheduled pairs',n_work,flush=True)
        doc['scheduled_pairs']=n_work
        extras=(tickets,)
    batch_size=2048 if packed_run else 32768
    for j in loop:
        for start in range(0,n_work,batch_size):
            count=min(n_work-start,batch_size)
            run('enumerateDH',count,128,n,start,count,j,cat,ok,state,g,chart,cost,roots,counters,*extras)
            pulse()
        if packed_run and counters[j,0].item()!=n_work:raise RuntimeError('sample mismatch')
        if survey:
            pulse(force=True)
            record=dict(zip(doc['counts'],host(counters[j])))
            doc['cohorts'].append(dict(cohort=j,**record))
            print('census',j,record,flush=True)
            checkpt()
            continue
        args=n,L,j,a.seed,cost,roots,cat,state,g,chart,X,G,I,S,rec,bad
        if variant is not None and hasattr(variant,'pick'):variant.pick(*args)
        else:launch('pickDH',(L,2),128,*args)
        pulse(force=True)
        record=dict(zip(doc['counts'],host(counters[j])))
        doc['cohorts'].append(record)
        print('cohort',j,record,host(bad),flush=True)
        checkpt()
        if bad.get().item():raise RuntimeError('Missing catalogue stripe')
    del cost,roots
    if survey:
        doc.update(end=CLOCK(),census_only=True)
        d.save(a.name,doc);fp.unlink()
        return
    doc.update(seed_states=host(X),index=host(I),slots=host(S),ranking=host(rec),
               catalog_names=names,screen_end=CLOCK())
    if getattr(a,'match',None):
        other=d.read(a.match)
        reference=[[r[k] for k in doc['counts']] for r in other['cohorts']]
        verify={}
        for tag,now,old in [('cohorts',counters,reference),('pairs',I,other['index']),
              ('slots',S,other['slots']),('states',X,other['seed_states']),('ranks',rec,other['ranking'])]:
            src=cp.asarray(old,dtype=now.dtype)
            if now.shape!=src.shape:raise RuntimeError(('shape mismatch',tag))
            verify[tag]=cp.max(cp.abs(now-src)).item()
            if not cp.all(now==src).item():raise ArithmeticError(('prepacked vs archive',verify))
        print('equal with original launch',verify,flush=True)
        doc.update(sample_comparison=verify)
        pulse()
    checkpt()
    if not a.scan:
        for stage in PLAN:
            start=CLOCK()
            launch('reset6',(1,),64,L)
            A,val,status=d.optimize(X,G,S,*stage)
            z,selected,idx,slot,out,log=finish(L,X,G,I,S,A,val,status)
            log.update(start=start,end=CLOCK(),conf=stage)
            doc['stages'].append(log)
            print('refine',stage,log['stats'],flush=True)
            checkpt()
        doc['endpoints']=dict(z=host(X),cost=host(val),status=host(status),state=host(A))
        doc['final']=d.replay(names,z,selected,idx,slot,out,(doc,g,ref))
    doc['end']=CLOCK();d.save(a.name,doc);fp.unlink()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--pairs',type=int,default=64)
    p.add_argument('--seed',type=int,default=18)
    p.add_argument('--check',action='store_true')
    p.add_argument('--scan',action='store_true')
    runjob(p.parse_args())
