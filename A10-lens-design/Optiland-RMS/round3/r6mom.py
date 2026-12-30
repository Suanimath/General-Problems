"""CUDA catalogues joined at the physical stop with eight primary aberration features."""
import argparse,time
from pathlib import Path
from r6height import FLAGS,finish,modules
from r6gpu_search import catalog,empty,down,launch,read,exported
import r6lag as L
from o6host import cp,pulse,ident

def main(a):
    t=time.monotonic()
    if Path(a.out).exists():raise FileExistsError(a.out)
    mod,aux,audit=modules()
    source='models/f4n5.report.json'
    ref=read(source)
    s,stop=exported(ref,audit)
    if stop!=5:raise ValueError('wrong stop')
    g,pick,near,cat=catalog(mod)
    base=empty(1,64)
    launch(mod,'seed',1,(s,g,pick,near,1,0,a.seed,base,stop,0.))
    m=cp.RawModule(code=Path('../../o6moments.cuh').read_text()+'\n'+Path('r6mom.cu').read_text(),options=FLAGS)
    n=a.width**3
    bank=empty(4,n,14)
    m.get_function('rmbank')(((n+63)//64,4),(64,),(s,base,g,near,a.width,a.skip,n,bank))
    pulse(force=True)
    print('half systems',bank.shape,a,flush=True)
    table=empty(2,n,a.strata,2)
    fn=m.get_function('rmjoin')
    for off in range(0,n,192):
        fn((min(n-off,192),a.strata,2),(128,),(bank,off,n,a.strata,a.changes,a.shape,a.penalty,a.match,table))
        pulse()
    z=empty(2*a.pairs,64)
    stats=empty(len(z),20)
    bad=cp.zeros(1,cp.int32)
    m.get_function('rmbest')((a.pairs,2),(128,),(base,g,near,bank,table,n,a.width,a.skip,a.pairs,a.strata,a.seed,z,stats,bad))
    pulse(force=True)
    if bad.get().item():raise RuntimeError(('invariant or selection',down(bad),down(stats[:2])))
    doc=dict(source=source,device=ident(),params=vars(a),official=False,catalog=cat,initial=down(z),
         arms=['constant powers and reduced distances','constant ray heights and physical distances'],
         fields='front back cost primary2 clip2 movement2 moves add_error height_error Petz_error det_error p_error S C Dplus E uFC uMean vFC vMean'.split(),
         screen=down(stats),base=down(base),screen_seconds=time.monotonic()-t)
    L.save(a.out,doc)
    print('match',doc['screen'][:2],flush=True)
    if not a.scan:finish(a,t,doc,mod,aux,audit,z,ref,stop)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name,i in [('width',20),('skip',0),('pairs',24),('strata',4),('changes',3),('seed',347),
                   ('steps',24),('keep',5),('audit',2),('polish',40)]:
        p.add_argument('--'+name,type=int,default=i)
    p.add_argument('--shape',type=float,default=3.)
    p.add_argument('--penalty',type=float,default=1.)
    p.add_argument('--match',type=float,default=0.)
    p.add_argument('--out',required=True)
    p.add_argument('--scan',action='store_true')
    a=p.parse_args()
    if not(2<=a.width<=40 and a.skip>=0 and a.width+a.skip<=64 and 1<=a.strata<=16 and
           a.pairs%a.strata==0 and 0<a.audit<=a.keep<=a.pairs):raise ValueError(a)
    main(a)
