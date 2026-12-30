"""Doublet, paired spectral transfer on a fixed d-line ABCD leaf.
Run only via o6submit.sh. All optical computations are CUDA binary64.
"""
import argparse
from functools import lru_cache
from pathlib import Path
import d6gpu as d
from d6gpu import ident,cp,host,run,pulse,launch,alloc
from d6gpu_atlas import metered_source,METERS,CLOCK

ARM=('preserve_power','FC_quintic','four_row_quartics','finite_aperture_quartics')
COUNTS=('leaf_valid','aperture_rays','FC_roots','FC_polynomials',
        'quartic_solves','proposal_rays','used_new_seed')
VALUES=('X_rel','Y_rel','small_loss','small_penalty','ABCD_diff',
        'row_reconstruction','model','axial_FC_delta','transverse_FC_delta',
        'best_start','n_transmitted','small_merit')

@lru_cache(None)
def module():
    return cp.RawModule(code=metered_source()+'\n'+Path('d6laurent.cu').read_text(),options=d.FLAGS)

def main(a):
    d.module=module
    if (Path('runs')/(a.name+'.json')).exists():raise FileExistsError(a.name)
    L=a.pairs
    plan=d.PLAN if not a.pilot else [(3,4,9,1.,.025),(5,7,11,6.,.01)]
    rec=dict(device=ident(),utc_start=CLOCK(),official=False,options=d.FLAGS,settings=vars(a),
             arms=ARM,plan=plan,stages=[],anchors=d.ANCHORS,values=VALUES)
    print('Laurent',rec,flush=True)
    names,cat,blocked,x,g,ids,slots,state,ref=d.inputs()
    rec['control']=d.archive_replay(g,slots,ref)
    X,G,I,S,ab,meta=d.pool(cat,blocked,x,g,ids,state,L)
    rec['pool']=meta
    diag=cp.empty((len(X),len(VALUES)))
    counts=cp.zeros((8,len(COUNTS)),cp.int32)
    rec['utc_generation']=CLOCK()
    run('generate6L',len(X),32,len(X),L,len(ARM),state,g,X,G,S,ab,diag,counts)
    pulse(force=True)
    rec.update(utc_local=CLOCK(),proposals=host(diag),seeds=host(X),
               generation=[dict(zip(COUNTS,i)) for i in host(counts)],index=host(I))
    print('generation',rec['generation'],flush=True)
    for item in plan:
        started=CLOCK()
        launch('reset6',(1,),64,L)
        A,val,short=d.optimize(X,G,S,*item)
        z,t,which,slot,st,rows,sums=d.shortlist(X,G,I,S,A,val,short,ab,g,L,len(ARM))
        cost=alloc((8,5))
        launch('read6',(1,),64,cost)
        rec['stages'].append(dict(start=started,end=CLOCK(),stage=item,picks=rows,counts=sums,
                      work=[dict(zip(METERS,m)) for m in host(cost)]))
        print('stage',item,sums,flush=True)
    rec['final']=d.replay(names,z,t,which,slot,st,(rec,g,ref))
    rec['catalogue']=names
    rec['endpoints']=dict(z=host(X),score=host(val),status=host(short),state=host(A))
    rec['utc_end']=CLOCK()
    d.save(a.name,rec)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--pairs',type=int,default=64)
    p.add_argument('--pilot',action='store_true')
    main(p.parse_args())
