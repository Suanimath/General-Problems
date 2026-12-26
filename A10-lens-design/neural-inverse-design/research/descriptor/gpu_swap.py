"""Symmetric post-selection glass substitutions on the two frozen winners.

No optimizer, no refitting to image quality. Keep every non-finite result
explicit. A first-surface Gaussian correction and relative defocus transport
are computed together on CUDA. Report observed full-factorial contrasts only.
"""
from pathlib import Path
from argparse import ArgumentParser
from math import comb
from base_dg import DATA,ROOT,CODE_F,EPD,FIXED,GLASS,CNAMES,inside,catalog,save,read,require
from gpu_runtime import Receipt,digest
from gpu_score import Scalar
from gpu_verify import Verify
from gpu_compare import same_device
import cupy as cp
import numpy as np
import os

N=64
def states(v,alt):
    require(len(v['ids'])==len(alt['ids'])==6 and v['free'] and alt['free'],'six materials and fixed submitted sensor')
    mask=((np.arange(N)[:,None]>>np.arange(6))&1).astype(bool)
    return np.where(mask,np.asarray(alt['ids']),np.asarray(v['ids']))

def transported(v,ids):
    """Match this source lens's focal length and relative image distance by construction."""
    q=np.asarray(v['q'])
    require(inside(q,1.e-8) and np.array_equal(ids[0],v['ids']),'source')
    event=cp.cuda.Event();end=cp.cuda.Event()
    event.record()
    k=cp.asarray(np.r_[q[:5],1.,q[5:10]],dtype=cp.float64)
    k=1./k;k[5]=0.
    n=cp.ones((11,N),dtype=cp.float64)
    n[cp.asarray(GLASS)]=cp.asarray(catalog()[0][:,0],dtype=cp.float64)[cp.asarray(ids.T)]
    gap=cp.asarray(np.r_[q[10:14],FIXED,q[14:18]],dtype=cp.float64)
    # Exclude the first refraction. Remaining matrix acts on height and n*slope.
    a=cp.ones(N);b=cp.zeros(N);c=cp.zeros(N);d=cp.ones(N)
    for i in range(11):
        if i:
            power=k[i]*(n[i]-n[i-1])
            c=c-power*a;d=d-power*b
        if i<10:
            a=a+(gap[i]/n[i])*c;b=b+(gap[i]/n[i])*d
    native=(c-d*k[0]*(n[0]-1.))
    target=native[0]
    safe=cp.abs(d)>1.e-12
    power=(c-target)/cp.where(safe,d,1.)
    safe&=cp.abs(power)>1.e-12
    rad=(n[0]-1.)/cp.where(safe,power,1.)
    back=-(a-power*b)/target
    sensor=back+(float(q[18])-back[0])
    result=cp.stack([rad,sensor,back,c-d*power,native],axis=1)
    require(result.dtype==cp.float64 and result.device.id==0,'CUDA correction')
    end.record();end.synchronize()
    valid=safe.get()
    y=result.get()
    require(valid[0] and np.isfinite(y[valid]).all() and abs(y[0,0]/q[0]-1.)<1.e-10 and
          abs(y[0,1]-q[18])<1.e-10 and np.max(abs(y[valid,3]-y[0,4]))<1.e-11,'transfer identity')
    target=float(-1./y[0,4])
    return y,valid,dict(target=target,back_mm=y[0,2],relative_mm=q[18]-y[0,2],
        device=int(result.device.id),dtype=str(result.dtype),batches=1,entries=N,event_ms=cp.cuda.get_elapsed_time(event,end))

def words():
    return {k:digest(ROOT/k) for k in ('gpu_swap.py','gpu_verify.py','gpu_score.py','gpu_wave.cu','wave.cpp','aim.hpp')}

def contrasts(a):
    """Mean log change for insertion into the original six slots, ordered uniformly."""
    require(len(a)==64 and all(x>0. for x in a),'positive complete factorial')
    x=np.log(a)
    v=np.array([sum((x[m+(1<<i)]-x[m])/(6*comb(5,m.bit_count())) for m in range(64) if not m&(1<<i))
                for i in range(6)])
    total=float(x[-1]-x[0])
    require(abs(v.sum()-total)<1.e-10,'allocation identity')
    B=x.copy()
    for i in range(6):
        y=B.reshape(-1,2,1<<i)
        a,b=y[:,0].copy(),y[:,1].copy()
        y[:,0]=(a+b)*.5;y[:,1]=(a-b)*.5
    squares=[float(sum(B[m]**2 for m in range(1,64)if m.bit_count()==d)) for d in range(1,7)]
    require(abs(sum(squares)-np.var(x))<1.e-9,'Parseval')
    return dict(per_element=v,total=total,variance_order=squares,
                joint_fraction=sum(squares[1:])/sum(squares)if sum(squares)>1.e-18 else None)

def summarize(rows):
    require(len(rows)==N and [r['mask']for r in rows]==list(range(N)),'complete substitution list')
    ok=[t for t in rows if 'F'in t]
    ratio=None
    if all('F'in rows[k] and rows[k]['F']>0. for k in (0,63)):
        ratio=rows[63]['F']/rows[0]['F']
    report=dict(scored=len(ok),issues=N-len(ok),with_loss=sum(t['terms']['dropped_x10']>0. for t in ok),
              all_swapped_ratio=ratio,eligible_interpretation=bool(len(ok)==N and all(t['F']>0 for t in ok)))
    if report['eligible_interpretation']:
        report.update(log_f=contrasts([t['F']for t in rows]))
        spot=[t['terms']['rms2'] for t in rows]
        if not report['with_loss'] and min(spot)>0.:
            report['log_spot']=contrasts(spot)
    return report

def one(scorer,verifier,v,w):
    ids=states(v,w)
    y,valid,meta=transported(v,ids)
    output=dict(same_tuple=int(np.count_nonzero(np.all(ids==ids[0],axis=1))),transport=meta)
    for mode in ('frozen','first_surface'):
        rows=[]
        for k in range(N):
            row=dict(mask=k,ids=ids[k].tolist())
            rows.append(row)
            q=np.asarray(v['q'],dtype=float).copy()
            if mode=='first_surface' and not np.array_equal(ids[k],ids[0]):
                if not valid[k]:
                    row.update(issue='singular');continue
                q[[0,18]]=y[k,:2]
                if not inside(q,1.e-9) or q[18]<3.:
                    row.update(issue='outside transport box',r0=float(q[0]),image_mm=float(q[18]));continue
            row.update(r0=float(q[0]),image_mm=float(q[18]),attempt=True)
            try:t=scorer(dict(f=CODE_F,q=q,ids=ids[k],free=True,F=0.))
            except ArithmeticError as ex:
                if str(ex)!='loss terms':raise
                row.update(issue='nonfinite or scalar mismatch')
                continue
            require(t['epd']==EPD and t['feasible_box'],'original domain')
            if k==0:require(t['F']==v['F'],'diagonal replay')
            if mode=='first_surface':require(abs(t['efl']-meta['target'])<1.e-7,'EFL transport')
            row.update(F=t['F'],terms=t['terms'],efl=t['efl'])
        require(rows[0].get('F')==v['F'],'source')
        output[mode]=dict(rows=rows,summary=summarize(rows))
    # Does the original versus joint comparison depend on allowing defocus?
    base=dict(f=CODE_F,q=v['q'][:18],ids=v['ids'],free=False,F=0.)
    nominal=scorer(base)
    require(abs(nominal['efl']-meta['target'])<1.e-7,'Gaussian replay')
    check=dict(F=nominal['F'],terms=nominal['terms'],efl=nominal['efl'])
    try:
        grid=verifier.grid(base)
        require(abs(grid['sensor']-meta['back_mm'])<1.e-7,'sensor shift')
        check.update(grid=grid)
    except ArithmeticError as ex:
        if 'independent CUDA ray failure' not in str(ex):raise
        check['issue']=str(ex)
    output['paraxial']=check
    return output

def evaluate(where,folder):
    require(os.environ.get('DG_GUARDED')=='1','use gpu_guard')
    rc=Receipt(where)
    score=Scalar(rc)
    verifier=Verify(rc)
    pair=read(folder/'paired.json')
    prefix=read(DATA/pair['groups']['prefix']/'gpu_origin.json')
    same_device(rc.meta,prefix['device'])
    out=dict(pair=digest(folder/'paired.json'),names=words(),source=verifier.sha,seed=pair['seed'])
    for name,other in [('original','joint'),('joint','original')]:
        v=read(DATA/pair['groups']['author' if name=='original'else 'branch']/'champion.json')[name]
        w=read(DATA/pair['groups']['author' if other=='original'else 'branch']/'champion.json')[other]
        require(pair[name]['F']==v['F'] and pair[other]['F']==w['F'] and v['free'] and w['free'],'frozen winners')
        out[name]=one(score,verifier,v,w)
        rc.sync()
        save(where/(name+'.partial.json'),out[name])
    out.update(bundles=verifier.stats)
    save(where/'swap.json',out)
    print('factorial',pair['seed'],[(k,out[k]['first_surface']['summary']['scored'])for k in ('original','joint')])

def publish(where,dest,folder):
    from gpu_post import compact
    rc=compact(where,dest)
    trial=read(where/'swap.json')
    pair=read(folder/'paired.json')
    require(trial['pair']==digest(folder/'paired.json') and trial['names']==words() and
            rc['uuid']==pair['uuid'] and trial['seed']==pair['seed'],'identity')
    require(len(trial['bundles'])==2 and all(r['dtype']=='float64' and r['cuda_id']==0 for r in trial['bundles']),'grid')
    calls=2
    for k,other in [('original','joint'),('joint','original')]:
        note=trial[k]['transport']
        require(note['dtype']=='float64' and note['device']==0 and note['entries']==64,'FP64')
        ids=states(dict(pair[k],free=True),dict(pair[other],free=True))
        for m in ('frozen','first_surface'):
            r=trial[k][m]
            require(np.array_equal(ids,[t['ids']for t in r['rows']]) and r['rows'][0]['F']==pair[k]['F'],'materials')
            s=summarize(r['rows'])
            for item in ('scored','issues','with_loss','all_swapped_ratio'):require(s[item]==r['summary'][item],'summary')
            if 'log_f'in s:require(np.allclose(s['log_f']['per_element'],r['summary']['log_f']['per_element'],rtol=0.,atol=1.e-12),'log F')
            calls+=sum(int(t.get('attempt',False)) for t in r['rows'])
            print(k,m,s['scored'],s['with_loss'],s['all_swapped_ratio'],s.get('log_f',{}).get('joint_fraction'))
        print(k,'paraxial',trial[k]['paraxial']['F'],trial[k]['paraxial'].get('grid',{}).get('max_poly_um'))
    require(2*calls==sum(t['designs'] for t in rc['counts'].values()),'two original evaluations per submission')
    save(dest/'swap.json',trial)

if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('where',type=Path)
    ap.add_argument('folder',type=Path)
    ap.add_argument('--publish',type=Path)
    args=ap.parse_args()
    if args.publish:publish(args.where,args.publish,args.folder)
    else:evaluate(args.where,args.folder)

