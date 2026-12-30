"""Six real glass elements. Change the pupil metric only for a finite warmup.
CUDA only. Every paired start has the same material, stop, geometry and budget.
"""
import argparse,time
from pathlib import Path
from r6height import FLAGS,finish,modules,radau
from r6gpu_search import Batch,catalog,empty,down,launch,read,exported,budget
from r6gpu import upload
import r6lag as L
from o6host import cp,pulse,ident

COLUMNS='raw common_sine2 common_departure astig_FC astig_secondary rest weighted expected closure xx yy sine2_fit outer FC_peak sec_peak common'.split()
def run(a):
    if Path(a.out).exists() or Path(a.out).with_suffix('.part').exists():raise FileExistsError(a.out)
    t=time.monotonic()
    mod,aux,audit=modules()
    src='models/f4n5.report.json';ref=read(src)
    s,stop=exported(ref,audit)
    if stop!=5:raise ValueError('stop')
    g,pick,near,cat=catalog(mod)
    base=empty(1,64)
    launch(mod,'seed',1,(s,g,pick,near,1,0,a.seed,base,stop,0.))
    pr=cp.RawModule(code=Path('../../o6project.cuh').read_text(),options=FLAGS)
    new=upload([a.weight]);old=cp.ones_like(new)
    fail=cp.zeros(1,cp.int32)
    doc=dict(start_device=ident(),params=vars(a),source=src,official=False,catalog=cat,
        arms=['native','pupil moments warmup then native'],moment_units='um^2 for energies, scaled amplitude for moments')
    def project(batch,W,amp,stats=False):
        b,r,m=W.shape
        if m!=30*batch.N or not W.flags.c_contiguous:raise ValueError('layout')
        report=empty(b*r,16) if stats else 0
        launch(pr,'o6Modes',b*r,(W,batch.p,batch.N,b*r,5,amp,r,report,fail),64)
        return report
    print('Project',a,doc['start_device'],flush=True)
    for nr,na in [(16,32),(32,64)]:
        # Half-pupil Gauss and reflection about the meridional plane.
        q=Batch(mod,stop,1,(nr,na,96),1.e5,2.e-7)
        W,A,bad,test=q.evaluate(base)
        rep=project(q,W,new,True)
        pulse(force=True)
        discrepancy=cp.abs(rep[0,0]/625.-ref['score'])
        rec=dict(zip(COLUMNS,down(rep[0])))
        rec.update(score=down(rep[0,0]/625.),abs_reference_error=down(discrepancy))
        print('modes',nr,rec,flush=True)
        if bad.item() or fail.item() or not (discrepancy<1.e-10).item():raise RuntimeError('reference')
        doc['modes'+str(nr)]=rec
    layer=radau(mod,aux,stop,1)
    def handler(q):
        def action(z,W):
            project(q,W,cp.where(z[:,51:52]>0.,new,old))
        return action
    # Weighting is linear. Apply it to all analytic derivatives including
    # the implicit ray aim and to every backtracking trial with its own tag.
    base[:,51]=1.
    layer.penalize_mode=handler(layer)
    doc['derivative']=layer.finite_difference(base)
    err=upload(doc['derivative']['relative_L2'])
    doc['max_relative']=down(cp.max(err,axis=0))
    print('finite difference',doc['max_relative'],flush=True)
    if fail.item() or not cp.all(cp.isfinite(err)).item():raise ValueError('projector derivative')
    doc['control_budget']=budget(mod)
    L.save(a.out,doc)
    if a.control:return
    prior=read(a.pool)
    if prior['source']!=src or prior['catalog']['order']!=cat['order']:raise ValueError('wrong pool')
    samples=upload(prior['initial'])
    if a.group>=0:samples=samples[a.group::2]
    if a.pairs>len(samples):raise ValueError('insufficient seeds')
    z=cp.repeat(samples[:a.pairs].copy(),2,axis=0)
    if cp.any(z[:,54]!=stop).item():raise ValueError('seed stop')
    z[::2,51]=0.;z[1::2,51]=1.
    doc['initial']=down(z)
    q=radau(mod,aux,stop,len(z))
    q.penalize_mode=handler(q)
    _,weighted=q.optimize(z,a.warm,3,1.5)
    q.penalize_mode=None
    W,_,bad,v=q.evaluate(z)
    rec=project(q,W,cp.broadcast_to(new,(len(z),4)).copy(),True)
    pulse(force=True)
    if fail.item():raise ValueError('closure error')
    doc['warm']=dict(native=down(v),weighted=down(weighted),states=down(z),budget=budget(mod),
        diagnostic_names=COLUMNS,diagnostic=down(rec),bad=down(bad))
    print('warm done',doc['warm']['budget'],flush=True)
    L.save(a.out,doc)
    finish(a,t,doc,mod,aux,audit,z,ref,stop)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True)
    p.add_argument('--weight',nargs=4,type=float,default=[.65,1.5,2.5,1.15])
    p.add_argument('--pool',default='runs/r6hermite1.json')
    p.add_argument('--control',action='store_true')
    for arg,x in [('seed',347),('group',-1),('pairs',12),('warm',12),('steps',26),('polish',52),('keep',5),('audit',2)]:
        p.add_argument('--'+arg,type=int,default=x)
    a=p.parse_args()
    if not(0<a.audit<=a.keep<=a.pairs and a.group in (-1,0,1)):raise ValueError(a)
    run(a)

