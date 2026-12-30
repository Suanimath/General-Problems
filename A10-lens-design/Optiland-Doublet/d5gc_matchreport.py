"""Read a frozen matched run, audit counters and replay selected candidates.

This report treats ray-matched prefix scores only as secondary diagnostics.
The actual selection exposure is a process-CPU budget with overshoot excluded.
"""
from pathlib import Path
from collections import defaultdict
import hashlib, json, sys, time
import numpy as np
from r2_extended import extend
extend()
from base import G,names,load,save as save_state
import audit
from d5gc_budget import decomposition,FIELDS
import d5gc_meter as mt
from d5gc_match import digest,save,check_runtime

def audit_design(d):
    z=np.array(d['z']);i=np.asarray(d['i'],int);s=d['s'];assert s==10
    status,b=mt.call(z,i,s,16,64,full=True,fixed=True)
    assert status==1 and b[27]>=0. and abs(b[26]-d['score'])<2.e-11
    sur=[dict(radius_mm=None,thickness_after_mm=0.,clear_radius_mm=6.25)]
    for j in range(4):
        sur.append(dict(radius_mm=1./b[j]if b[j]!=0. else None,
             thickness_after_mm=b[j+4],clear_radius_mm=b[12+j//2]))
    shape=dict(prescription=dict(surfaces=sur,stop_surface=0,stop_radius_mm=6.25),
          geometry=dict(elements=[dict(front_surface=1+2*j,refractive_indices_FdC=G[i[j]])for j in range(2)]))
    obj=audit.System(shape);energies=[]
    for n,m in [(16,64),(32,128)]:
        pu,w=audit.pupil(n,m)
        def impact():return np.array([[obj.trace(theta,k,pu)[0]for k in range(3)] for theta in FIELDS])
        X=impact();old=obj.z[-1];obj.z[-1]=old+1.;V=impact()-X;obj.z[-1]=old
        y=decomposition(X,V,w)
        target=d['score' if n==16 else 'dense']
        assert abs(y['score']-target)<1.e-9
        energies.append(dict(n=n,m=m,score=y['score'],G=y['G'],C=y['C'],terms=y['sum_um2']))
    rows=[obj.field(theta,8,24,True) for theta in np.arange(0.,3.0001,.125)]
    tests=dict(efl=obj.efl,epd=obj.epd,aberration=abs(obj.focus[0]-obj.focus[2]),sensor=b[7],
         max_distortion_pct=max(abs(r['distortion_pct'])for r in rows),
         min_radial_margin=min(r['radial_margin_mm']for r in rows),
         min_travel=min(r['min_travel_mm']for r in rows),min_cos2=min(r['min_cos2']for r in rows),
         aim=max(r['max_stop_miss_mm'] for r in rows))
    okay=(99.<=obj.efl<=101. and tests['aberration']<=.1 and tests['sensor']>=60.
          and tests['max_distortion_pct']<=.5 and tests['min_radial_margin']>=-1.e-11
          and tests['min_travel']>=-1.e-11 and tests['min_cos2']>0. and tests['aim']<5.e-11)
    nrays=9*(2*(16*64+1+32*128+1))+25*3*(8*24+1+1440)
    return dict(passed=bool(okay),reference=tests,cartesian=energies,rays_external=nrays)
def quantiles(a):
    return None if not a else np.quantile(a,[0.,.25,.5,.75,1.]).tolist()
def prefix(rows,idx0,limit_rays=None,limit_ns=None):
    valid=rows[:,11]==1
    if limit_rays is not None:valid&=rows[:,8]<=limit_rays
    if limit_ns is not None:valid&=rows[:,6]<=limit_ns
    valid&=np.any(rows[:,:2]!=idx0[None],axis=1)
    seq=rows[valid]
    if not len(seq):return None
    return float(seq[:,4].min())
def audit_records(src,r,reference):
    part=Path('runs/'+src+'_parts')/('%s_%d_%s.npz'%(r['key'],r['seed'],r['arm']))
    assert digest(part.read_bytes())==r['sha256']
    with np.load(part)as data:
        w=data['records'];z=data['z'];h=json.loads(str(data['log']))
    assert h=={k:v for k,v in r.items()if k!='sha256'}
    c=r['counts']
    assert c['rays_started']>=c['rays_finished']and c['trace_calls']>=c['traces_finished']
    assert c['jacobians_started']>=c['jacobians_finished']
    assert c['total_rays']==c['rays_started']+c['gc_rays']
    assert len(w)==len(z)==r['work'].get('completed',0)and int(sum(w[:,5]))==r['work'].get('valid16',0)
    i0=load(r['key'])[1]
    if len(w):
        assert w[-1,6]<=round(1.e9*r['cap_s'])
        assert w[-1,8]<=c['total_rays']
        assert np.all(np.diff(w[:,6:11],axis=0)>=0.)
    win=r['winners'].get('new',{})
    assert prefix(w,i0)==win.get('score')
    return w
def increments(values):
    out={}
    for factor,pairs in {'ranking_B_minus_T':[('B','T'),('BD','TD'),('BE','TE'),('BED','TED')],
                 'expert_E_minus_direct':[('TE','T'),('TED','TD'),('BE','B'),('BED','BD')],
                 'inverse_D_minus_raw':[('TD','T'),('BD','B'),('TED','TE'),('BED','BE')]}.items():
        if not all(a in values and b in values for a,b in pairs):continue
        delta=np.array([np.subtract(values[a],values[b])for a,b in pairs])
        out[factor]=dict(pairs=pairs,seed_average_differences=delta.mean(0).tolist(),
                        aggregate_quantiles=quantiles(delta.mean(0).tolist()))
    return out
def run(src='d5gc_pilot',export='0'):
    started=time.process_time()
    engine,boot=check_runtime()
    root=Path('runs/'+src+'.json')
    doc=json.loads(root.read_bytes())
    cfg=doc['config'];source=digest(root.read_bytes())
    assert cfg['engine']==engine
    for f,h in cfg['inputs'].items():
        if f.endswith('json'):assert digest(Path(f).read_bytes())==h
    data=doc['rows']
    assert len(data)==len(cfg['seeds'])*len(cfg['keys'])*len(cfg['arms'])
    refs={k:json.loads(Path('models/'+k+'.report.json').read_bytes())['score']for k in cfg['keys']}
    archive={tuple(json.loads(f.read_bytes())['ids'])for f in Path('models').glob('r3fit90*.json')if '.'not in f.stem}
    groups=defaultdict(dict);records={}
    for r in data:
        key,seed,a=r['key'],r['seed'],r['arm']
        groups[key,seed][a]=r
        records[key,seed,a]=audit_records(src,r,refs[key])
    out=[];effect={};wins=[];ray_caps={}
    for k in cfg['keys']:
        idx0=load(k)[1]
        times={};rays={}
        for seed in cfg['seeds']:
            g=groups[k,seed]
            assert len({r['universe_hash'] for r in g.values()})==1 and set(g)==set(cfg['arms'])
            ray_caps[k+'_'+str(seed)]=min(int(records[k,seed,a][-1,8])if len(records[k,seed,a])else 0 for a in g)
        for a in cfg['arms']:
            grp=[groups[k,s][a]for s in cfg['seeds']]
            costs=[r['cpu_s']for r in grp]
            new=[r['winners'].get('new',{}).get('score')for r in grp]
            ray=[prefix(records[k,s,a],idx0,limit_rays=ray_caps[k+'_'+str(s)])for s in cfg['seeds']]
            incumbent=lambda v:[min(refs[k],t)if t is not None else refs[k]for t in v]
            times[a]=incumbent(new);rays[a]=incumbent(ray)
            complete=sum(r['work'].get('completed',0)for r in grp)
            ok=sum(r['work'].get('valid16',0)for r in grp)
            rows=[r for r in grp if 'new' in r['winners']]
            if rows:
                best=min(rows,key=lambda r:r['winners']['new']['score'])
                win=dict(**best['winners']['new'],key=k,seed=best['seed'],arm=a,
                         trace_id=best['sha256'],anchor_score=refs[k])
                win['seen_r3fit90']=tuple(win['ids'])in archive
                wins.append(win)
                print(k,a,'new',win['score'],'seed',win['seed'],win['ids'],flush=True)
            result=dict(key=k,arm=a,completed=complete,valid16=ok,rate=ok/complete if complete else None,
                  feasible_new_runs=len(rows),seed_scores_new=new,seed_bests=times[a],
                  ray_seed_new=ray,ray_seed_bests=rays[a],wins=sum(t<refs[k]for t in times[a]),
                  quantiles_best=quantiles(times[a]),quantiles_new=quantiles([v for v in new if v is not None]),
                  quantiles_raybest=quantiles(rays[a]),costs=costs,
                  duration_s=sum(costs),wall_s=sum(r['wall_s']for r in grp),
                  decision_time_s=sum(r['decision_s']for r in grp),
                  excluded_tail_s=sum(r['excluded_overrun_s']for r in grp),
                  exhausted=sum(r['end']=='exhausted' for r in grp),
                  rays=sum(r['counts']['total_rays']for r in grp),gradient=sum(r['counts']['jacobians_started']for r in grp),
                  scored16=sum(r['work'].get('full_checks',0)for r in grp),dense=sum(r['work'].get('dense_checks',0)for r in grp),
                  calls=sum(r['counts']['trace_calls']for r in grp),failures=sum(
                       r['counts']['trace_calls']-r['counts']['traces_finished']for r in grp),
                  algebraic_gradient=sum(r['work'].get('algebraic_jacobians',0)for r in grp),
                  optical_models=sum(r['work'].get('model_evaluations',0)for r in grp),
                  quintics=sum(r['work'].get('quintics',0)for r in grp),
                  inverse_retained=sum(sum(r['work'].get('seed_code_'+str(k),0)for k in (2,3,4,6,7,8))for r in grp))
            out.append(result)
        effect[k]=dict(budget=increments(times),ray=increments(rays))
    audited=[]
    for key in cfg['keys']:
        trial=sorted((w for w in wins if w['key']==key),key=lambda v:v['score'])
        used=set()
        for w in trial:
            pair=tuple(w['i'])
            if pair in used:continue
            used.add(pair)
            record=audit_design(w)
            if int(export) and record['passed']:
                index=len(audited)
                label=src+'_v%02d'%index
                if not Path('models/'+label+'.json').exists():
                    save_state(label,np.array(w['z']),np.array(w['i']),w['s'],5,0.)
                verify=json.loads(Path('models/'+label+'.json').read_bytes())
                assert verify['ids']==w['ids'] and abs(w['score']-verify['score'])<1.e-9
                record['label']=label
            audited.append(dict(**w,**record))
            if len(used)==3:break
    result=dict(src=src,source=source,cfg=cfg,reference=refs,prior_pairs=len(archive),rows=out,effects=effect,
           ray_limits=ray_caps,winners=wins,audits=audited,postprocess_s=time.process_time()-started)
    save(Path('runs/'+src+'_summary.json'),result)
    print('summary',len(out),'verified pairs',len(audited),'external retests',result['postprocess_s'])
if __name__=='__main__':run(*sys.argv[1:])
