"""Stop-based exact half lens traces, tangent correction, and dense CUDA join."""
import argparse,time
from pathlib import Path
from r6height import FLAGS,finish,modules,radau
from r6gpu_search import catalog,empty,down,launch,read,exported,budget
import r6lag as L
from o6host import cp,pulse,ident
def run(a,compare=None):
    t=time.monotonic()
    if Path(a.out).exists():raise FileExistsError(a.out)
    mod,aux,audit=modules()
    src='models/f4n5.report.json'
    ref=read(src)
    s,stop=exported(ref,audit)
    if stop!=5:raise ValueError('wrong stop')
    g,pick,near,cat=catalog(mod)
    base=empty(1,64)
    launch(mod,'seed',1,(s,g,pick,near,1,0,a.seed,base,stop,0.))
    layer=radau(mod,aux,stop,1)
    if layer.N!=36:raise ValueError('grid')
    W,A,bad,_=layer.evaluate(base,True)
    gram=empty(24,24);inv=empty(28,28);check=empty(5)
    launch(mod,'gram',24*24*32,(W,1,layer.N,gram))
    m=cp.RawModule(code='\n'.join(Path(x).read_text() for x in ['../../o6moments.cuh','r6mom.cu','r6finite.cu']),options=FLAGS)
    def K(label,grid,block,*args):m.get_function(label)(grid,(block,),args)
    K('rfinverse',(1,),128,gram,A,a.eta,inv,check,bad)
    pulse(force=True)
    print('KKT',down(check),a,flush=True)
    if bad.get().item():raise RuntimeError('anchor KKT')
    n=a.width**3
    v=empty(1143,4*n);shifts=empty(4*n,23);stats=empty(4*n,6)
    count=cp.zeros(4,cp.uint64)
    for off in range(0,4*n,384):
        take=min(4*n-off,384)
        trial=empty(take,64)
        K('rfload',((take+127)//128,),128,base,g,near,a.width,a.skip,n,off,take,trial)
        ray,con,failed,_=layer.evaluate(trial)
        K('rfcorrect',(take,),128,W,A,inv,trial,ray,con,failed,a.eta,n,off,v,shifts,stats,count)
        pulse()
    pulse(force=True)
    tt=time.monotonic()-t
    print('real bundles passed',down(count),flush=True)
    chunks=(n+31)//32
    tiles=empty(2,n,a.strata,chunks,2)
    rows=2*n*a.strata
    table=empty(rows,2)
    for off in range(0,chunks,4):
        K('rftiles',(min(chunks-off,4),chunks,2),128,v,stats,n,off,a.changes,a.penalty,a.trust,a.strata,chunks,tiles)
        pulse()
    K('rfpack',((rows+127)//128,),128,tiles,rows,chunks,table)
    if compare is not None:
        del tiles,v,ray,con
        z,measure=compare(a,mod,m,layer,base,g,near,W,A,inv,table,shifts,stats)
        doc=dict(source=src,device=ident(),official=False,params=vars(a),catalog=cat,
                 initial=down(z),trace_seconds=tt,KKT=down(check),half_counts=down(count),
                 budget=budget(mod),screen_seconds=time.monotonic()-t,**measure)
        L.save(a.out,doc)
        del table,shifts
        if not a.scan:finish(a,t,doc,mod,aux,audit,z,ref,stop)
        return
    z=empty(2*a.pairs,64);record=empty(len(z),12)
    K('rfrank',(a.pairs,2),128,base,g,near,table,n,a.width,a.skip,a.pairs,a.strata,
       a.seed,shifts,stats,v,a.eta,a.penalty,a.trust,z,record,bad)
    pulse(force=True)
    if bad.get().item():raise RuntimeError(('join or selection',down(bad)))
    print('join',down(record[:2]),flush=True)
    doc=dict(source=src,device=ident(),official=False,params=vars(a),catalog=cat,initial=down(z),
        arms=['fixed surface powers and reduced distances','fixed axial heights and physical distances'],
        screen=down(record),fields='front rear changes cost residual min_slack penalty2 step_max norm2 prior2 check contact_check'.split(),
        screen_seconds=time.monotonic()-t,trace_seconds=tt,KKT=down(check),half_counts=down(count),
        budget=budget(mod))
    L.save(a.out,doc)
    if not a.scan:
        del tiles,v,shifts,table,ray,con
        finish(a,t,doc,mod,aux,audit,z,ref,stop)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name,i in [('width',12),('skip',0),('pairs',24),('strata',4),('changes',2),('seed',347),
                   ('steps',24),('keep',5),('audit',2),('polish',40)]:
        p.add_argument('--'+name,type=int,default=i)
    p.add_argument('--eta',type=float,default=.0003)
    p.add_argument('--penalty',type=float,default=60.)
    p.add_argument('--trust',type=float,default=.0003)
    p.add_argument('--out',required=True)
    p.add_argument('--scan',action='store_true')
    a=p.parse_args()
    if not(2<=a.width<=21 and a.skip>=0 and a.width+a.skip<=64 and a.strata in (1,2,4,8) and
           a.pairs%a.strata==0 and 0<a.audit<=a.keep<=a.pairs):raise ValueError(a)
    run(a)
