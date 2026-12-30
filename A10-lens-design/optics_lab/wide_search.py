"""Retraction of two-grid adjoint directions onto the true aperture contacts.

The optical scorer is unmodified. Only geometry generation in the search
stage uses adjustable nominal engineering margins. All arithmetic is CUDA.
"""
from contextlib import chdir
import hashlib, json
from pathlib import Path
from types import SimpleNamespace
import w6audit,w6clear
from w6gpu import cp,get,unpack,upload,pulse,NV,NC,NZ
from w6blank import controls,adapt
from w6pareto import Joint,mat,arrayint
from w6opt import Solver
from .optics import require,dump
from .cli import DIR,wide_evidence
from .contrast import attribute
from .clearance import inspect

W=DIR['wide']
REF=W/'models/w6blank2.optiland.json'
REPORT=W/'runs/w6audit_blank2_disk.json'
CONTACT=W/'runs/w6contact1.json'
# Numbers are literal configuration, including a positive reserve at every
# affected surface. Only selected OUTER blank pairs need smaller apertures.
PROFILES={
    'reference':dict(risk='original',floors=('1.000001','.000012'),cap='.999990'),
    'allocation':dict(risk='radial',floors=('1.0000002','.000004'),cap='.999990'),
    'contact':dict(risk='smaller nominal margins',floors=('1.0000001','.000002'),cap='.999998',
                    t='2.0000015',edge='1.0000015',back='12.0000015',ttl='79.999997',
                    dist='.01999997',ef='23.52000012',fn='3.80000005'),
}
# Contact pairs are E2, E3/E4 and E6, indexed in the 16-slot internal chart.
NARROW=(2,3,4,5,6,7,10,11)
def control(profile):
    p=PROFILES[profile]
    d=controls('fine')
    if profile=='reference':return d
    scale,floor=p['floors']
    mask='||'.join('i=='+str(i) for i in NARROW)
    d['sqrt(env.h[i])*1.000010+.000120']=(
        '(('+mask+')?(sqrt(env.h[i])*'+scale+'+'+floor+'):'
        '(sqrt(env.h[i])*1.000001+.000012))')
    d['.999954']=p['cap']
    if 't' in p:
        d.update({'ef=23.52001,fn=3.800002':'ef='+p['ef']+',fn='+p['fn'],
           '12.00006':p['back'],':2.00006)':':'+p['t']+')',':1.00006)':':'+p['edge']+')',
           '79.99988':p['ttl'],'.019998':p['dist']})
    return d


class Guided(Joint):
    def __init__(self,src,seed,profile,extra=()):
        self.params=control(profile)
        p=src['params']
        self.mode=profile
        with chdir(W):
            Solver.__init__(self,tuple(p['order']),p['rim'],extra=(
                'w6pixel.cuh','../o6disp.cuh','w6pull.cuh','w6glass.cuh','w6morse.cuh',*extra),
                adapt=lambda source:adapt(source,self.params))
        self.which=arrayint(src['kkt']['active'])
        self.m=len(self.which)
        self.base=upload(src['source_lens']).reshape(1,NV)
        self.H=mat(src['lagrangian'])
        self.A=mat(src['probe_diff'])
        self.mu=upload(src['kkt']['mu'])
        self.glass=src['glass']
        self.seed=seed
        if None in self.glass or self.glass!=seed['glass']:raise ValueError('glass mismatch')
        self.ignore=cp.ones(NC,cp.bool_)
        self.ignore[self.which]=False
        self.centre,_=self.init([seed])
        require(cp.abs(self.centre[0,37:85]-self.base[0,37:85])<1.e-14,'glass changed')
        self.initial=mat(seed['direct'])[:2]
        self.base_ref=[]
        self.refresh(4.e-6)
        self.low=cp.asarray([0.],cp.float64)
        self.best=self.centre.copy()

    def refine(self,iterations=2):
        a=SimpleNamespace(radius=.0015,weights=[.95,1.],fractions=[1.],shift=0.,
                          reserve=3.e-10,fix=4,fd=4.e-6)
        anchor=self.initial[:,0]
        best=None
        trace=[]
        previous=cp.asarray(1.e30,cp.float64)
        for step_index in range(iterations):
            if step_index:self.refresh(a.fd)
            before,g,_=self.at(self.centre,True)
            d,kkt=self.solve2(g,a)
            trial,_,c,q,walk=self.path(a,d)
            table=cp.empty((len(trial),2,9),cp.float64)
            for i in range(len(trial)):
                table[i],_,_=self.at(trial[i:i+1],False)
                pulse()
            delta=table[:,:,0]-anchor
            valid=(c.min(1)>-1.e-10)&(q[:,12]>0.)&(q[:,11]==0.)&cp.isfinite(table).all(axis=(1,2))
            # Improve the primary grid subject to a genuine improvement on both.
            both=valid&(delta<-1.e-12).all(axis=1)
            score=cp.where(both,table[:,0,0],cp.inf)
            idx=int(score.argmin().item())
            accept=(score[idx]<previous).item()
            log=dict(before=dump(before[:,0]),delta=dump(delta),eligible=dump(valid),
                     dual_weights=kkt['weights'],min_dual=kkt['min_dual'],
                     primal=kkt['primal'],stationarity=kkt['stationarity'],restore=walk['restore'],
                     min_slack=dump(c.min(1)),choice=idx if accept else None)
            trace.append(log)
            print(self.mode,'step',step_index,log,flush=True)
            if not accept:break
            self.centre=trial[idx:idx+1].copy()
            previous=score[idx]
            best=dict(unpack(get(self.centre[0])),glass=self.glass,
                      physical_stop=True,stop_surface=5,air34=False,
                      direct=dump(table[idx]),profile=self.mode,iteration=step_index)
        return best,trace


def lens_bytes(state,name,engine):
    raw=json.loads(engine.make_lens(state,name))
    non=[s for s in raw['surface_group']['surfaces'][1:-1] if not s['is_stop']]
    p=PROFILES[state['profile']]
    scale,floor=p['floors']
    # Remove the template's auxiliary radial pad. Heat, materials and MTF
    # never enter this conversion. All lenses keep strict non-stop clearance.
    orig=cp.asarray([s['aperture']['r_max'] for s in non],cp.float64)
    heights=(orig-.000120)/1.000010
    chosen=cp.asarray([i in NARROW for i in range(16) if i not in (5,6)],cp.bool_)
    radii=cp.where(chosen,heights*float(scale)+float(floor),heights*1.000001+.000012)
    require(cp.isfinite(radii)&(radii>heights)&(radii<=orig),'radial allowance')
    for row,r in zip(non,dump(radii),strict=True):row['aperture']['r_max']=r
    return (json.dumps(raw,indent=2)+'\n').encode()


def audit(path,engine,save,label):
    raw=Path(path).read_bytes()
    with chdir(W):
        report=engine.audit(json.loads(raw),False,True,None)
    report.update(input=str(path),input_kind='disk_lens',lens_sha256=hashlib.sha256(raw).hexdigest())
    save(label+'.disk',report)
    if not report['independent_pass_with_fine_distortion']:
        print('audit failed',report['mechanical'],report['rays'],flush=True)
        return report,None
    edges=Path('runs')/(label+'.edge.json')
    args=SimpleNamespace(out=str(edges.resolve()),lenses=[str(Path(path).resolve())],steps=46)
    with chdir(W):w6clear.main(args)
    return report,edges


def review(src,path,engine,label,save,ref):
    report,edge=audit(path,engine,save,label)
    if edge is None:return dict(eligible=False)
    raw=src.read(edge)
    info=wide_evidence(src,path,report,raw)
    save(label+'.binding',info)
    diff=attribute(ref,report)
    save(label+'.difference',diff)
    margin=inspect(src.model('wide',path),short=12)
    save(label+'.separation',margin)
    errors=cp.asarray([diff[g]['delta'] for g in ('grid256','grid512')],cp.float64)
    require(margin_on_device(report),'nonpositive optical or mechanical reserve')
    result=dict(eligible=True,better_both=dump(cp.all(errors<-1.e-12)),
                scores=[info['score256'],info['score512']],delta=dump(errors),
                min_clearance_mm=info['minimum_nonstop_margin_mm'],
                throughput=[report[g]['min_mean_bulk_intensity'] for g in ('grid256','grid512')],
                sha=info['lens_sha256'],official=False)
    print('disk review',label,result,flush=True)
    return result


def margin_on_device(report):
    m=report['mechanical']
    a=cp.asarray([m[x] for x in ('min_cap','min_edge','min_center','bfd','ttl','efl','f_number')],cp.float64)
    b=cp.asarray(report['distortion']['fine_signed'],cp.float64)
    return ((a[0]>0.)&(a[1]>1.)&(a[2]>2.)&(a[3]>12.)&(a[4]<80.)&
            (a[5]>23.52)&(a[5]<24.48)&(a[6]>3.8)&(a[6]<4.2)&(cp.abs(b)<.02))


def experiment(cmd,src,save):
    profiles={'wide1':['reference','allocation','contact'],'wide2':['contact']}[cmd]
    state=src.read(W/'runs/w6blank2.best.json')
    contact=src.read(CONTACT)
    w6=w6audit.Engine(fft_check=True)
    records={}
    # Regenerate an independent reference from the archived prescription.
    # Keep the old audit solely as a reproducibility check.
    old=src.read(REPORT)
    ref,edge=audit(REF,w6,save,'anchor')
    if edge is None:raise ValueError('archived reference no longer passes')
    info=wide_evidence(src,REF,ref,src.read(edge))
    save('anchor.binding',info)
    save('anchor.response',wide_evidence(src,REF,ref,derivative=True))
    scores=cp.asarray([info['score256'],info['score512']],cp.float64)
    archived=cp.asarray([old[k]['score'] for k in ('grid256','grid512')],cp.float64)
    require(cp.abs(scores-archived)<1.e-12,'archive drift')
    require(cp.abs(scores-mat(state['direct'])[:2,0])<1.e-12,'seed drift')
    records['anchor']=dict(scores=dump(scores),replay_delta=dump(scores-archived),
                           sha=info['lens_sha256'],official=False)
    print('replayed',records['anchor'],flush=True)
    for profile in profiles:
        eng=Guided(contact,state,profile)
        best,trace=eng.refine(2)
        save(profile+'.steps',dict(profile=PROFILES[profile],controls=eng.params,trace=trace))
        del eng
        if not best:
            records[profile]=dict(improved=False)
            continue
        save(profile+'.state',best)
        where=Path('models')/('w6lab_'+profile+'.optiland.json')
        with chdir(W):payload=lens_bytes(best,'w6lab_'+profile,w6)
        with where.open('xb') as f:f.write(payload)
        records[profile]=review(src,where,w6,profile,save,ref)
    return records
