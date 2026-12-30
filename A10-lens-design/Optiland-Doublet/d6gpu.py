"""GPU-only doublet search, paired d-line matrix replacement and FP64 replay.

The host only moves literal data, controls launches, and writes reports. No
numerical CPU fallback. The reference CLI requires NumPy CPU and is not invoked.
Use this from the shared GPUQ launcher with o6host on PYTHONPATH.
"""
import json
import sys
from functools import lru_cache
from pathlib import Path

from o6host import ident, pulse
import cupy as cp

ANCHORS = ['d5_bestApex', 'd5_bphUpper']
METRICS = ('score', 'G_um2', 'C_um2', 'passes_gpu_checks', 'failed_rays',
           'max_distortion', 'abs_FC_mm', 'f_mm', 'min_edge_mm',
           'gap_mm', 'cap_fraction', 'r1_mm', 'r2_mm', 'min_flight_mm',
           'min_cos', 'power1', 'power2', 'minus_archived_if_reference')
COUNTS = ('traceable', 'screen_pass', 'different', 'different_pass',
          'failed_exchange_fallback', 'max_ABCD_error_pre_margin', 'accepted_moves')
FLAGS = ('--std=c++17', '--fmad=false', '--prec-div=true', '--prec-sqrt=true')
ARMS = ('unchanged_shapes', 'constant_powers', 'new_gap', 'spherical_front_stop')
PLAN = [(3, 4, 30, 1., .025), (5, 7, 24, 6., .01), (7, 10, 14, 90., .004)]

def read(path):
    return json.loads(Path(path).read_text())

def cuda_source():
    # Only the textual GPU-compatible portion is read. Do not import the old
    # Python frontend: that frontend constructs quadrature and ranks on CPU.
    src=Path('d4_native.cpp').read_text()
    head=src[src.index('constexpr int NC'):src.index('extern "C" int d4_trace')]
    head=head.replace('inline ','__device__ __forceinline__ ')
    head=head.replace('bool init(','__device__ bool init(').replace('bool aim(','__device__ bool aim(')
    head=head.replace('for(int k:{1,0,2}){','for(int _a=0;_a<3;_a++){int k=_a==2?2:1-_a;')
    head=head.replace('int trace(','__device__ int trace(')
    head=head.replace('std::hypot','hypot').replace('std::fill_n(g,NC,1.);','for(int i=0;i<NC;i++)g[i]=1.;')
    qp=src[src.index('constexpr int NZ='):src.index('struct Buffer')]
    qp=qp.replace('inline ','__device__ __forceinline__ ').replace('constexpr double weight','__device__ __constant__ double weight')
    qp=qp.replace('copy_n(t,p,d);','for(int i=0;i<p;i++)d[i]=t[i];')
    code=(head+qp+Path('d4_solver.cu').read_text()).replace('abs(','fabs(')
    code+='\n'+Path('d6gpu_seed.cu').read_text()+'\n'+Path('d6gpu_fixed.cu').read_text()
    return code

@lru_cache(None)
def module():
    return cp.RawModule(code=cuda_source(), options=FLAGS)

@lru_cache(None)
def kernel(name):
    return module().get_function(name)

def launch(name,grid,block,*args):
    packed=tuple(cp.int32(x) if type(x) is int else cp.float64(x) if type(x) is float else x for x in args)
    kernel(name)(grid,(block,),packed)

def run(name,count,block,*args):
    launch(name,((count+block-1)//block,),block,*args)

def host(a):
    return a.get().tolist()

def transfer(a):
    return cp.asarray(a,dtype=cp.float64)

def ints(a):
    return cp.asarray(a,dtype=cp.int32)

def alloc(n):
    return cp.empty(n,cp.int32)

def inputs():
    glass=read('glass.json')
    more=read('runs/r2_qualify.json')['frozen_n_and_k']
    excluded=read('excluded.json')
    # Identifiers are only used to unpack the archived files. GPU unique6
    # validates, de-duplicates and marks the spectra available for selection.
    for label in more:
        glass.setdefault(label,more[label])
    names=list(glass)
    labels={key:i for i,key in enumerate(names)}
    cat=transfer(list(glass.values()))
    blocked=ints([key in excluded and key not in more for key in names])
    models=[read('models/'+p+'.json') for p in ANCHORS]
    x=transfer([p['z'] for p in models])
    g=transfer([[glass[key] for key in p['ids']] for p in models])
    ids=ints([[labels[key] for key in p['ids']] for p in models])
    slot=ints([p['slot'] for p in models])
    state=transfer([p['state'] for p in models])
    ref=transfer([read('models/'+p+'.report.json')['score'] for p in ANCHORS])
    return names,cat,blocked,x,g,ids,slot,state,ref

@lru_cache(None)
def quadrature(nr,na,rim=4,edge=1.,full=0):
    size=nr*(na if full else na+1)+1+rim
    p=cp.empty((size,3))
    run('samples6',size,128,nr,na,rim,edge,full,size,p)
    return p

def archive_replay(g,slot,ref):
    files=[read('models/'+key+'.optiland.json') for key in ANCHORS]
    rows=[]
    for record in files:
        surfaces=record['surface_group']['surfaces']
        if not surfaces[1]['is_stop'] or surfaces[1]['geometry']['type']!='Plane':
            raise ValueError('The two archive references must use the first tangent stop chart')
        lens=surfaces[2:-1]
        rows.append([p['geometry']['radius'] for p in lens]
                    +[p['thickness'] for p in lens]+[surfaces[1]['aperture']['r_max']])
    data=transfer(rows)
    state=cp.zeros((len(rows),16))
    run('archived6',len(rows),32,len(rows),data,g,state)
    return audit(state,g,slot,ref)

def audit(state,g,s,ref=None,retain=False):
    B=len(state)
    raw=cp.empty((B,39,15))
    flag=cp.zeros(1,cp.int32)
    result={};grids=[]
    for nr,na,rim,edge in [(16,64,256,.999999),(32,128,720,1.)]:
        P=quadrature(nr,na,rim,edge,1)
        metrics=cp.empty((B,18))
        launch('bundles6',(39,B),128,state,g,s,P,len(P),raw)
        run('audit6',B,64,state,g,s,raw,ref if ref is not None else cp.uint64(0),B,metrics,flag)
        pulse()
        grids.append(metrics)
        result[f'{nr}x{na}']=[dict(zip(METRICS,row)) for row in host(metrics)]
    if flag.get().item():
        print('reference calibration failed',result,flush=True)
        raise RuntimeError('Calibration rejected by the GPU')
    return (result,grids) if retain else result

def pool(cat,blocked,x,g,ids,state,L):
    n=len(cat)
    keep=alloc(n);count=cp.zeros(1,cp.int32)
    run('unique6',n,128,cat,n,blocked,keep,count)
    chunks=(n*n+127)//128
    d=cp.empty((2,chunks));p=alloc((2,chunks))
    for start in range(0,chunks,4096):
        launch('pairs6',(min(4096,chunks-start),2),128,state,g,cat,keep,n,start,chunks,d,p)
        pulse()
    pairs=alloc((2,L,2));keys=cp.empty((2,L))
    launch('stripe6',(L,2),128,d,p,chunks,L,n,ids,pairs,keys)
    B=2*len(ARMS)*L
    X=cp.empty((B,9));G=cp.empty((B,6));I=alloc((B,2));S=alloc(B);ab=cp.empty(B)
    run('seeds6',B,64,x,state,g,cat,pairs,L,len(ARMS),X,G,I,S,ab)
    pulse()
    return X,G,I,S,ab,dict(unique=host(count),stripes=L,indices=host(pairs),proxy=host(keys))

def optimize(X,G,S,n,m,steps,mu,damp,eps=2.e-8,limit=.85,reps=8):
    P=quadrature(n,m)
    B,N=len(X),len(P)
    if reps not in (8,9):
        raise ValueError("The free interlens pupil requires 9 trials per row")
    M=18*N+25
    h=1.e-7
    A=cp.zeros((B,32))
    Y=cp.empty((B,reps,M));W=cp.empty((B,reps,M-25))
    U=cp.empty((B,M));H=cp.empty((B,reps,reps))
    status=alloc((B,reps));short=alloc(B);acc=cp.zeros(B,cp.int32)
    d=cp.full(B,damp,cp.float64);T=cp.empty_like(X);cost=cp.empty(B)
    for j in range(steps):
        run('eval4',B*reps,64,X,G,S,P,N,B,reps,eps,.47,h,Y,W,A,status)
        run('normal4',B*96,96,Y,status,H,B,reps,M,h)
        run('trial4',B,64,X,S,Y,status,H,T,d,B,reps,M,h,mu,limit,eps,1,0,0.)
        run('eval4',B,64,T,G,S,P,N,B,1,eps,.47,h,U,W,A,short)
        run('accept4',B,64,X,T,Y,U,d,acc,B,reps,M,mu)
        pulse()
    run('eval4',B,64,X,G,S,P,N,B,1,eps,.47,h,U,W,A,short)
    run('final4',B,64,X,U,A,cost,acc,B,M,mu,steps,reps)
    pulse(force=True)
    return A,cost,short

def shortlist(X,G,I,S,A,cost,short,ab,archive,L,arms):
    chunks=len(X)//L
    count=chunks*3
    winners=alloc(count)
    summary=cp.empty((chunks,7))
    run('pick6',chunks,64,chunks,L,arms,G,archive,cost,A,short,ab,winners,summary)
    z=cp.empty((count,9));g=cp.empty((count,6));which=alloc((count,2))
    slot=alloc(count);state=cp.empty((count,16))
    run('gather6',count,64,count,winners,X,G,I,S,A,z,g,which,slot,state)
    pulse()
    return z,g,which,slot,state,host(winners),[dict(zip(COUNTS,row)) for row in host(summary)]

def replay(names,z,g,which,slot,state,comparison=None):
    scores,grids=audit(state,g,slot,retain=True)
    if comparison is not None:
        record,archive,ref=comparison
        index=alloc(4);stats=cp.zeros((4,9))
        run('summary6',4,32,len(state),*grids,g,archive,ref,index,stats)
        pulse()
        fields=['passed_rows_with_duplicates','score16','score32','minus_apex','percent_over_apex',
                'minus_bph','G_um2','C_um2','closure_error']
        groups=['overall','outside_two_anchors','apex_pair','bph_pair']
        record['summary']={k:dict(row=j,values=dict(zip(fields,m)) if j!=-1 else None)
                           for k,j,m in zip(groups,host(index),host(stats))}
        print('CUDA selection',record['summary'],flush=True)
    return [dict(ids=[names[i] for i in pair],z=row,slot=s,state=sp,grid16=m,grid32=d)
            for pair,row,s,sp,m,d in zip(host(which),host(z),host(slot),host(state),
                                         scores['16x64'],scores['32x128'])]

def save(tag,record):
    if not tag.startswith('d6gpu') or '/' in tag:
        raise ValueError('Use a d6gpu tag')
    path=Path('runs')/(tag+'.json')
    with path.open('x') as f:
        json.dump(record,f,allow_nan=False,indent=1)
        f.write('\n')
    print('saved',path,flush=True)

def pilot(tag='d6gpu_pilot',L=64,plan=PLAN,calibrate_only=False):
    record=dict(device=ident(),anchors=ANCHORS,official=False,settings=FLAGS)
    print('GPU doublet',record,flush=True)
    names,cat,blocked,x,g,ids,slot,state,ref=inputs()
    record['control']=archive_replay(g,slot,ref)
    print('archived replay',record['control'],flush=True)
    if calibrate_only:
        save(tag,record)
        return
    X,G,I,S,ab,meta=pool(cat,blocked,x,g,ids,state,L)
    print('GPU catalog distinct',meta['unique'],flush=True)
    record.update(pool=meta,arms=ARMS,plan=plan,stages=[],order=['same_pair','all','different_pair'])
    for stage in plan:
        A,val,short=optimize(X,G,S,*stage)
        z,u,j,s,t,rows,counts=shortlist(X,G,I,S,A,val,short,ab,g,L,len(ARMS))
        record['stages'].append(dict(stage=stage,selected=rows,counts=counts))
        print('stage',stage,counts,flush=True)
    record['final']=replay(names,z,u,j,s,t,(record,g,ref))
    save(tag,record)
    for row in record['final']:
        print('checked',row['ids'],row['slot'],row['grid16']['score'],row['grid32']['score'],
              row['grid32']['passes_gpu_checks'],flush=True)
    pulse(force=True)

if __name__=='__main__':
    command=sys.argv[1]
    if command=='pilot':pilot(*sys.argv[2:])
    elif command=='calibrate':pilot('d6gpu_calibration',calibrate_only=True)
    else:raise ValueError(command)
