"""Paired real-glass comparison on CUDA, including the reverse sequence.

Use exactly the same GPUQ guard as d6gpu.py. No CPU solver or scoring path.
A shared exhaustive scan uses the archived pairs as reference charts only.
Every input pair in a usable chart is excluded from competition for a seed.
"""
from pathlib import Path
from functools import lru_cache
from datetime import datetime, timezone
import sys
import cupy as cp
import d6gpu as base
from d6gpu import (read, transfer, ints, alloc, launch, run, host, pulse,
                   inputs, audit, optimize, replay, save, ident)

ARCHIVE = ['d5_bestApex','d5_bphUpper','d5_bestLift','d5_bestBackEqual',
           'd5_bestA','d5_thawBPM','d5_thawNBM','r3exchangeR0_locked','r3split1']
POLICY = ['d_power','linear_chord','single_replay','two_replays']
PLAN = [(3,4,42,1.,.023),(5,6,28,7.,.009),(7,9,25,75.,.003)]
COUNTERS = ['source_flint','source_crown','pairs_flint','pairs_crown','history_flint','history_crown',
            'profile_rays_flint','profile_rays_crown','flint_none','flint_one','flint_two','flint_three',
            'crown_none','crown_one','crown_two','crown_three']
METERS = ['bundle_calls','started_rays','trace_failures','jacobians','completed_bundles']
STATS = ['accepted_steps','attempted_bundles','traceable','screen_feasible','best_penalized',
         'best_screen_feasible_or_sentinel','second_screen_feasible_or_sentinel','n_feasible_saved']
CLOCK = lambda: datetime.now(timezone.utc).isoformat()

# No alterations to the solver arithmetic. Insert counters around each
# trace, including all rejected steps, perturbed bundles and failure exits.
LEDGER = r'''
__device__ int meter6[8*5];
__device__ int group6;
extern "C" __global__ void reset6(int L){
    int t=threadIdx.x;
    if(t<40)meter6[t]=0;
    if(!t)group6=L;
}
extern "C" __global__ void read6(int *a){
    if(threadIdx.x<40)a[threadIdx.x]=meter6[threadIdx.x];
}
'''
def metered_source():
    src=base.cuda_source()
    for before,after in [
        ('bool fixed=false)', 'bool fixed,int *started)'),
        ('double ox,oy,err;', '++(*started);double ox,oy,err;'),
        ('int got=trace(', 'int started=0;int got=trace('),
        ('W+k*(m-NC),false);','W+k*(m-NC),false,&started);'),
        ('status[k]=got;', '''status[k]=got;
            int *account=meter6+(b/group6)*5;
            atomicAdd(account,1);
            atomicAdd(account+1,started);
            atomicAdd(account+2,int(got<1));
            atomicAdd(account+3,int(t==0 && reps>1));
            atomicAdd(account+4,int(got>0));''')]:
        if src.count(before)!=1: raise RuntimeError('Trace source changed: '+before)
        src=src.replace(before,after)
    src=LEDGER+src+'\n'+Path('d6gpu_atlas.cu').read_text()
    return src

@lru_cache(None)
def compiled():
    return cp.RawModule(code=metered_source(), options=base.FLAGS)

def sources(names):
    # The filenames only select the immutable input archive. All eligibility,
    # chart selection and collision checks are performed by kernels.
    files=ARCHIVE+[f'r3fit90{k}' for k in range(180)]
    records=[read('models/'+key+'.json') for key in files]
    glasses=read('glass.json')
    for key,row in read('runs/r2_qualify.json')['frozen_n_and_k'].items():
        glasses.setdefault(key,row)
    return files,transfer([p['z'] for p in records]),transfer(
          [[glasses[k] for k in p['ids']] for p in records]),ints([p['slot'] for p in records]),transfer(
          [p['score'] for p in records])

def prepare(cat,blocked,names,L,tiles,record):
    chart,X,G,S,Q=sources(names)
    n,H=len(cat),len(X)
    keep=alloc(n);count=cp.zeros(1,cp.int32)
    run('unique6',n,128,cat,n,blocked,keep,count)
    R=cp.empty((H,15,62));J=cp.empty((H,7,60));inv=cp.empty((H,7,7))
    bias=cp.empty(H);ok=alloc(H);nr=cp.zeros(1,cp.int32);ledger=cp.zeros(24,cp.int32)
    run('atlas_build',H*15,64,H,X,G,S,R,nr)
    run('atlas_invert',H,64,H,R,Q,G,J,inv,bias,ok,ledger)
    D=cp.empty((H,2,n));owners=alloc(n*n)
    run('atlas_dist',n*H*2,128,n,H,cat,G,keep,ok,D)
    pulse(force=True)
    record.update(charts=chart,chart_sign=host(ok),chart_rays=host(nr),unique=host(count))
    for offset in range(0,n*n,65536):
        m=min(n*n-offset,65536)
        run('atlas_owner',m,128,n,H,offset,m,cat,keep,ok,D,Q,owners,ledger)
        pulse()
    print('owner counts',host(ledger),flush=True)
    score=cp.empty((4,n*n))
    for offset in range(0,n*n,tiles):
        m=min(n*n-offset,tiles)
        run('atlas_score',m,64,n,offset,m,owners,cat,X,G,S,R,J,inv,bias,score,ledger)
        pulse()
    flag=cp.zeros(1,cp.int32);picks=alloc(8*L);criterion=cp.empty(8*L)
    launch('atlas_select',(L,8),128,n,L,owners,score,picks,criterion,flag)
    pulse(force=True)
    if flag.get().item():
        print('insufficient candidates',host(ledger),flush=True)
        raise RuntimeError('A catalogue stripe has no traceable prescription')
    size=len(picks)
    x=cp.empty((size,9));g=cp.empty((size,6));slot=alloc(size);ids=alloc((size,2));a=alloc(size)
    run('atlas_make',size,64,n,L,owners,picks,cat,X,G,S,R,J,inv,bias,x,g,ids,slot,a,ledger)
    pulse(force=True)
    record['catalog']=dict(zip(COUNTERS,host(ledger)))
    record['seed_build_rays']=host(ledger[16:])
    record['seeds']=dict(archive_index=host(a),pair=host(ids),criteria=host(criterion),
                         z=host(x),slots=host(slot))
    print('catalogue screen',record['catalog'],flush=True)
    return x,g,ids,slot

def finish(L,X,G,I,S,A,val,short):
    summary=cp.empty((8,8));winners=alloc(24)
    flag=cp.zeros(1,cp.int32);meter=alloc((8,5))
    launch('read6',(1,),64,meter)
    launch('atlas_finish',(1,),32,L,val,short,A,winners,summary,flag)
    pulse()
    if flag.get().item():raise RuntimeError('All the geometry starts failed in a cohort')
    z=cp.empty((24,9));g=cp.empty((24,6));which=alloc((24,2))
    slot=alloc(24);state=cp.empty((24,16))
    run('gather6',24,64,24,winners,X,G,I,S,A,z,g,which,slot,state)
    pulse()
    stats=[dict(zip(STATS,a)) for a in host(summary)]
    work=[dict(zip(METERS,a)) for a in host(meter)]
    return z,g,which,slot,state,dict(stats=stats,work=work,rows=host(winners))

def main(tag='d6gpu_atlas1',mode='full'):
    if mode not in ('smoke','full','wide'):raise ValueError(mode)
    # L is solely a launch dimension and the number of starts per cohort.
    L={'smoke':8,'full':64,'wide':128}[mode]
    plan=PLAN if mode!='smoke' else [(3,4,5,1.,.023)]
    base.module=compiled
    record=dict(device=ident(),official=False,utc_start=CLOCK(),options=base.FLAGS,policies=POLICY,
                orientations=['flint_front','crown_front'],stripes=L,plan=plan,stages=[],
                kept_order=['penalized','feasible_best','feasible_next'],mode=mode)
    print('starting',record,flush=True)
    names,cat,blocked,x,g,ids,s,state,ref=inputs()
    archive=g
    record['control']=base.archive_replay(archive,s,ref)
    print('calibration',record['control'],flush=True)
    record['utc_screen_start']=CLOCK()
    X,G,I,S=prepare(cat,blocked,names,L,16384,record)
    record['utc_screen_end']=CLOCK()
    for item in plan:
        start=CLOCK()
        launch('reset6',(1,),64,L)
        A,val,short=optimize(X,G,S,*item)
        z,g,which,slot,state,row=finish(L,X,G,I,S,A,val,short)
        row.update(config=item,start=start,end=CLOCK())
        record['stages'].append(row)
        print('search',row,flush=True)
    record['catalog_names']=names
    record['endpoints']=dict(z=host(X),cost=host(val),status=host(short),state=host(A))
    record['final']=replay(names,z,g,which,slot,state,(record,archive,ref))
    record['utc_end']=CLOCK()
    save(tag,record)
    for row in record['final']:
        print('replay',row['ids'],row['grid16']['score'],row['grid32']['score'],
              row['grid32']['passes_gpu_checks'],flush=True)
    pulse(force=True)

if __name__=='__main__':main(*sys.argv[1:])
