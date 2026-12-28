"""Count charged forward positions from saved schedules, including polish.

The finite-difference path launches all nine perturbations before picking
columns. The two linear systems may have different dimensions despite the
same forward grid budget. This is not a time or memory comparison.
"""
import json,sys
from pathlib import Path
from hashlib import sha256
import numpy as np
from base import grid

def read(key):return json.loads(Path('runs/'+key+'.json').read_bytes())

def n(k):return len(grid(k)[0])

def steps(items):
    return 9*(11*sum(j*n(k)for k,mu,j in items)+n(5))

def run(tag='r3cost'):
    assert 'reps=dim+1 if jac else 1'in Path('gpu.py').read_text()
    solver=Path('r3_rearfit.py').read_text()
    assert 'y=grids(z,g,S,k,eps,True)'in solver and 'trial[:,mask]+=step'in solver
    assert 'f2=grids(trial,g,S,k,eps)'in solver and 'out=grids(z,g,S,5,0.)'in solver
    common=read('r3fit90');selection=read('r3matched90')
    assert common['box_count']==selection['proposals']==1080
    unit=steps(common['stages'])
    assert selection['quota']==12 and unit==402021
    with np.load('runs/r3fit90.npz')as a:
        assert a['raw'].shape==a['fixed_z'].shape==a['free_z'].shape==(1080,9)
        assert np.all(np.unique(a['ids'],return_counts=True)[1]==selection['quota'])
    race=read('r3tour_audit')
    device,kernel,f,rounds=race['common'][:4]
    assert common['device']==device
    small=f['gradient_slots']+f['terminal_slots']
    assert small==race['pre_polish_slots']==20610288 and f['stage1']+f['stage2']==8272
    small_full=small+f['polish_count']*steps(f['polish_schedule'])
    assert small_full==37530000
    scans=[]
    for prefix in ('r3phyE','r3phyR'):
        d=read(prefix+'best')
        with np.load('runs/'+prefix+'best.npz')as a:
            for j,r in enumerate(d['history'],1):
                assert a['z'+str(j)].shape==(r['checked'],9)
        full=0
        for offset in range(64):
            shard=read(prefix+'_%03d'%offset)
            assert shard['kernel']==kernel and shard['device']==device and shard['schedule']==rounds
            assert shard['offset']==offset and shard['stride']==64 and shard['rule']==0
            q=9*sum((count+1)*a*b for count,(a,b),*rest in rounds)
            assert q==shard['weighted_rays'] and 18*n(5)==shard['terminal_ray_slots']
            full+=shard['n']*(q+18*n(5))
        assert full==19057821750
        extra=[r['checked']*steps(r['cost'])for r in d['history']]
        scans.append(dict(label=prefix,seed=shard['key'],pairs=1125750,initial=full,polish=extra,total=full+sum(extra),
                 pre_ratio=full/small,total_ratio=(full+sum(extra))/small_full))
    match=dict(starts=common['box_count'],single=unit,pair=unit*12,per_arm=unit*1080,total=unit*2160)
    source={k:sha256(Path(k).read_bytes()).hexdigest()for k in ('base.py','gpu.py','r3_rearfit.py','r3_physical.py','r3_tournament.py')}
    result=dict(device=device,source=source,fit90=match,tournament=dict(initial=small,total=small_full),full=scans)
    Path('runs/'+tag+'.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(match,scans[-1])

if __name__=='__main__':run(*sys.argv[1:])

