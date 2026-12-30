"""Transfer a common geometry to all 15 pair positions, both ranking rules."""
from contextlib import chdir
from pathlib import Path
import r6gpu_search as r
from .cli import DIR
from .optics import FLAGS,cp,dump,pulse,require
from .proposal import proposals
from .spot_recheck import crosscheck

R=DIR['rms']
ARMS=['dispersion_distance','real_ray_projection']


def _save_stage(stem,batch,z,iterations,trust,keep,save):
    history,scores=batch.optimize(z,iterations,3,trust)
    short,stats=batch.shortlist(z,scores,keep)
    data=dict(rows=ARMS,stats=stats,steps=iterations,trials=3,nodes=batch.N,
              trace_budget=r.budget(batch.m),end=dump(short),proxy=dump(cp.where(cp.isfinite(scores),scores,0.)),
              finite_rows=dump(cp.isfinite(scores).all(1)))
    print('R6',stem,stats,flush=True)
    save(stem,data)
    return short


def experiment(cmd,src,save):
    if cmd not in ('rms1','rms2'):raise ValueError(cmd)
    report=src.read(R/'models/f4n5.report.json')
    au=cp.RawModule(code=(R/'r6gpu_audit.cu').read_text(),options=FLAGS)
    code='#define R6_METER 1\n'+'\n'.join((R/x).read_text() for x in ('r6gpu_rays.cu','r6gpu_opt.cu'))
    mod=cp.RawModule(code=code,options=FLAGS)
    with chdir(R):
        s,stop=r.exported(report,au)
        g,pick,near,cat=r.catalog(mod)
    pulse()
    base=r.empty(1,64)
    r.launch(mod,'seed',1,(s,g,pick,near,1,0,72493,base,stop,0.))
    require(cp.abs(g[pick].ravel()-s[24:42])<1.e-13,'R6 anchor index mismatch')
    proposal=proposals(src,'rms','f4n5',cat['order'],2,
                       [.03] if cmd=='rms1' else [.004,.12],save)
    starts=[]
    for i,j,pairs in proposal:
        idx=pairs.transpose(0,2,1,3).reshape(-1,2)
        ptr=cp.broadcast_to(pick[None],(len(idx),6)).copy()
        ptr[:,i],ptr[:,j]=idx[:,0],idx[:,1]
        x=cp.repeat(base,len(idx),axis=0)
        x[:,24:42]=g[ptr].reshape(len(ptr),-1)
        x[:,42:48]=ptr
        x[:,48]=.02
        x[:,50]=1+16*(cp.arange(len(idx))//2+len(starts)*len(idx)//2)
        x[:,51]=cp.arange(len(idx))%2
        starts.append(x)
    z=cp.concatenate(starts)
    require(cp.isfinite(z),'bad R6 transfer')
    save('rms_start',dict(pairs=dump(z[:,42:48]),rows=ARMS,order=cat['order']))
    coarse=r.Batch(mod,stop,len(z),(3,6,16),1.e3,3.e-6)
    top=_save_stage('rms_coarse',coarse,z,24,2.,5,save)
    fine=r.Batch(mod,stop,len(top),(6,12,32),1.e5,5.e-7)
    final=_save_stage('rms_polish',fine,top,36,.65,2,save)
    full=r.Batch(mod,stop,len(final),(12,24,128),1.e6,2.e-7)
    physical,val=full.physical(final)
    require(cp.isfinite(physical),'nonfinite final state')
    audits=[]
    metrics=[]
    for i in range(len(final)):
        params=physical[i]
        r.launch(au,'setup',1,(params,params,0.,stop,params,1),1)
        line=[]
        for grid in ((16,64,0.,256,.999999,15),(32,128,.351,1440,1.,15)):
            line.append(r.check(au,params,stop,report['score'],*grid))
        metrics.append([[x['score'],x['cuda_checks_passed']] for x in line])
        audits.append(line)
    a=cp.asarray(metrics,cp.float64)
    ok=(a[:,:,1]==1.).all(1)
    summary=[]
    indices=dump(final[:,42:48].astype(cp.int32))
    for k,name in enumerate(ARMS):
        valid=ok & (cp.arange(len(final))%2==k)
        item=dict(arm=name,passed=dump(valid.sum()))
        if cp.any(valid).item():
            j=cp.where(valid,a[:,0,0],cp.inf).argmin()
            item.update(winner=dump(j),scores=dump(a[j,:,0]),delta=dump(a[j,:,0]-report['score']),
                        materials=[cat['order'][i] for i in indices[j.item()]])
            item['check']=crosscheck(src,'rms',physical[j],item['materials'],stop,a[j,:,0],
                                    report['score'],save,'rms_check'+str(k))
        summary.append(item)
    save('rms_audit',dict(physical=dump(physical),selected=dump(final),audit=audits,
                           summary=summary,budget=r.budget(mod)))
    print('paired R6',summary,flush=True)
    return summary
