"""D6 small compilation units, FP64, CUDA only.

Dispatch the unchanged solver from the pilot cache. Only the added candidate
generator and ray counters need their own compilation units. No host fallback.
"""
import argparse
from functools import lru_cache
from pathlib import Path

import d6gpu as base
import d6gpu_atlas as atlas
from d6gpu import cp,pulse
from o6host import ident

original_module=base.module
EXTRA_FLAGS=base.FLAGS+('--Ofast-compile=mid',)
def section(text,begin,end):
    p=text.index(begin)
    return text[p:text.index(end,p+len(begin))]

def background():
    seed=Path('d6gpu_seed.cu').read_text()
    audit=Path('d6gpu_fixed.cu').read_text()
    common=section(seed,'__device__ inline double sq6','extern "C" __global__ void unique6')
    common+=section(seed,'struct Matrix6','// Preserve d-line powers')
    common+=section(seed,'__device__ inline bool before6','extern "C" __global__ void pairs6')
    common+=section(seed,'__device__ inline bool exchange6','extern "C" __global__ void seeds6')
    common+=audit[:audit.index('extern "C" __global__ void bundles6')]
    return common

@lru_cache(None)
def partial(name):
    if name=='meter':
        text=atlas.metered_source()
        src=text[:text.index('constexpr int NZ=')]
        src+=section(text,'// One bundle per thread.','// r^T r,')
    elif name=='sign':
        src=background()+Path('d6sign.cu').read_text()
    else:
        chart=Path('d6gpu_atlas.cu').read_text()
        if name=='laurent':
            chart=chart[:chart.index('extern "C" __global__ void atlas_build')]
            chart+=Path('d6laurent.cu').read_text()
        elif name!='atlas':raise ValueError(name)
        src=background()+chart
    # Keep large helpers out of the expansion of call sites. This is only
    # compiler inlining control, never fast math or reduced precision.
    if name!='meter':
        for sig in ('bool fixed6','bool small_atlas','void scan_atlas'):
            src=src.replace('__device__ inline '+sig,'__device__ __noinline__ '+sig)
    print('load CUDA unit',name,EXTRA_FLAGS,flush=True)
    return cp.RawModule(code=src,options=EXTRA_FLAGS,backend='nvrtc')

class Split:
    @staticmethod
    def get_function(key):
        if key in ('eval4','read6','reset6'):lib=partial('meter')
        elif key=='generate6L':lib=partial('laurent')
        elif key.startswith('atlas_'):lib=partial('atlas')
        elif key in ('starts6sg','common6sg'):lib=partial('sign')
        else:lib=original_module()
        return lib.get_function(key)

ARMS=('front_direct','front_limit','expand_direct','expand_limit')
TRACK=('proposals','regular_front','polynomials','roots','reconstructed',
       'sign_domain','sign_counterexamples','aperture_calls','aperture_rays','transmitted')
ATTR=('seed_merit','axial_identity_error_mm','A','B_F_minus_B_C','gap','max_gap','rear_thickness',
      'stop','root_chosen','z0','z1','z2','z3','z4','z5','z6')
def sign(a):
    from d6gpu import launch,run,host
    from d6gpu_atlas import CLOCK,METERS
    base.module=Split
    L=a.pairs
    names,cat,blocked,x,g,ids,sl,state,ref=base.inputs()
    control=base.archive_replay(g,sl,ref)
    X,G,I,S,ab,meta=base.pool(cat,blocked,x,g,ids,state,L)
    plan=base.PLAN if not a.pilot else [(3,4,9,1.,.025),(5,7,11,6.,.01)]
    data=dict(device=ident(),utc_build=CLOCK(),settings=vars(a),official=False,
              options=EXTRA_FLAGS,anchors=base.ANCHORS,arms=ARMS,fields=ATTR,
              control=control,pool=meta,plan=plan,stages=[])
    N=len(X)
    values=cp.zeros((N,len(ATTR)))
    counts=cp.zeros((8,len(TRACK)),cp.int32)
    run('common6sg',N,64,N,L,X,S)
    for i in range(0,N,32):
        launch('starts6sg',(min(32,N-i),),64,i,L,a.starts,state,g,G,X,S,ab,values,counts)
        pulse()
    data.update(utc_local=CLOCK(),proposals=host(values),seeds=host(X),index=host(I),slots=host(S),
                generation=[dict(zip(TRACK,c)) for c in host(counts)])
    print('generation',data['generation'],flush=True)
    checkpoint=Path('runs',a.name+'.partial')
    import json
    def temporary():
        checkpoint.write_text(json.dumps(data,allow_nan=False)+'\n')
    temporary()
    for item in plan:
        st=CLOCK()
        launch('reset6',(1,),64,L)
        A,cost,Q=base.optimize(X,G,S,*item)
        z,t,idx,slot,out,rows,summary=base.shortlist(X,G,I,S,A,cost,Q,ab,g,L,len(ARMS))
        meter=base.alloc((8,5))
        launch('read6',(1,),64,meter)
        data['stages'].append(dict(start=st,end=CLOCK(),stage=item,picks=rows,
                           counts=summary,work=[dict(zip(METERS,c)) for c in host(meter)]))
        print('sign',item,summary,flush=True)
        temporary()
    data.update(catalogue=names,final=base.replay(names,z,t,idx,slot,out,(data,g,ref)),
        endpoints=dict(z=host(X),score=host(cost),state=host(A),status=host(Q)),utc_end=CLOCK())
    base.save(a.name,data)
    checkpoint.unlink()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('case',choices=['atlas','laurent','sign'])
    p.add_argument('name')
    p.add_argument('--pairs',type=int,default=64)
    p.add_argument('--starts',type=int,default=128)
    p.add_argument('--mode',choices=['smoke','full','wide'],default='full')
    a=p.parse_args()
    if not a.name.startswith('d6gpu') or '/' in a.name:raise ValueError(a.name)
    if Path('runs',a.name+'.json').exists():raise FileExistsError(a.name)
    a.pilot=a.mode=='smoke'
    a.compilation=dict(auxiliary=EXTRA_FLAGS,solver=base.FLAGS)
    print('D6 split units',ident(),a,flush=True)
    if a.case=='laurent':
        import d6laurent
        d6laurent.module=Split
        d6laurent.main(a)
    elif a.case=='atlas':
        atlas.compiled=Split
        atlas.main(a.name,a.mode)
    else:sign(a)
if __name__=='__main__':main()
