"""Search 6 real spectra at once under either native or moment-biased merit.
The reweighted score only orders tuples. Every destination is optimized and
replayed with the same physical objective after catalogue locking.
"""
from pathlib import Path
import time,argparse
from o6host import cp,pulse
from o6pair import Graph
import r6lag as L, r6cone as C
from r6free import response
from r6arc import finish
from r6gpu_search import Batch,kernel,empty,down,budget,read
from r6height import FLAGS

def search(opt,base,g,use,a,domain_map=None):
    tri=Path('r6tri.cu').read_text()
    if tri.count('goal+=(b>>1)*6;')!=1:raise RuntimeError('rtMove')
    tri=tri.replace('goal+=(b>>1)*6;','goal+=b*6;')
    aux=Path('r6tree.cu').read_text()
    if any(name!='graph' for name in a.method):
        from r6suffix import Suffix
        aux+='\n'+Path('r6suffix.cu').read_text()
        if 'look' in a.method:aux+='\n'+Path('r6look.cu').read_text()
    mod=C.build(False,True,'hard',tri+'\n'+aux)
    proj=cp.RawModule(code=Path('../../o6project.cuh').read_text(),options=FLAGS)
    def K(key,grid,threads,*args):
        params=tuple(cp.int32(x) if type(x)==int else cp.float64(x) if type(x)==float else x for x in args)
        mod.get_function(key)(grid,(threads,),params)
    order=cp.asarray(a.order,cp.int32)-1
    mask=cp.sum((((a.force>>order)&1)<<cp.arange(6,dtype=cp.int32))).item()
    pg=Batch(opt,5,1,(7,14,48),2.e4,6.e-7)
    v=base.copy()
    if a.node:
        raw=read(a.source)['variation']['virtual'][a.node-1]['states'][a.tangent]
        v=cp.asarray([raw],cp.float64)
    v[:,51]=2
    blank=cp.zeros((1,6),cp.int32)
    doc=dict(stages=[],groups=[],anchor=down(v),shared_budget=None,order_mask=mask,
        summary='paired real destinations with shared reference and projection, control amplitudes 1',
        costs='local loss um^2 including regularization, check columns: local/625 direct_discrepancy number_changed bad_mask')
    W,A,bad=L.batch42(opt,v,pg.p);n=len(g);p=n+1
    if bad.item():raise RuntimeError('invalid anchor')
    doc['shared_budget']=budget(opt)
    dest=cp.empty((2*a.accept,6),cp.int32)
    for arm,amp in enumerate(([1.,1.,1.,1.],a.weight)):
        t0=time.monotonic()
        raw=W.copy();ampdev=cp.asarray(amp,cp.float64)
        stats=empty(42,16);err=cp.zeros(1,cp.int32)
        kernel(proj,'o6Modes',1,(raw,pg.p,pg.N,42,5,ampdev,0,stats,err),threads=64)
        U=empty(1,42,42)
        mod.get_function('cgram')((42*42,1),(128,),(raw,30*pg.N,U))
        pulse()
        if err.item():raise RuntimeError('moment closure')
        Q,S,_,diag,sig=response(mod,v,g,blank,a,(raw,A,bad,U,30*pg.N),0)
        if diag[0,0].item():raise RuntimeError(('base LCP',down(diag)))
        row=dict(arm=arm,weight=amp,optical=down(stats[0]),max_identity=cp.max(stats[:,8]).item(),
                 diagnostics=down(diag),contacts=down(sig),metric=down(Q))
        print('model',arm,row['optical'],row['diagnostics'],flush=True)
        for control in (True,False):
            ids=cp.empty((6,p),cp.int32);d=empty(6,p,3);dims=cp.empty(6,cp.int32)
            if domain_map is None:
                K('treeMap',(6,),1,v,base,g,use,n,order,a.radius,6 if control else p,ids,d,dims)
            else:
                domain_map(arm,control,v,base,g,use,order,ids,d,dims)
            if (dims==0).any().item():raise RuntimeError(('catalogue anchor not found',down(dims)))
            method=a.method[arm]
            if method=='graph':
                plan=Graph(dims,mask)
                K('treeTables',((plan.D+127)//128,plan.D,36),128,p,order,d,Q,*plan.args,plan.u)
                pulse()
                dual=plan.diffuse(a.sweeps,a.changes,a.high)
                paths,energy,rec=plan.search(a.changes,a.high,a.width)
            else:
                plan=Suffix(K,dims,mask,a.changes,a.high,p,order,d,Q)
                paths,energy,rec,dual=plan.search(a.width,method=='sets',method=='look')
            rec.update(method=method)
            prefix=(p,order,ids,d,Q,dims,mask,a.changes,a.high)
            rec.update(dual=dual,dimensions=down(dims))
            print('graph',control,rec['dimensions'],dual['dual'][-1],rec['lower'],rec['best'],flush=True)
            rows=len(paths);real=cp.empty((rows,6),cp.int32);score=empty(rows,4)
            K('treeCheck',((rows+127)//128,),128,*prefix,rows,paths,energy,real,score,0)
            pulse()
            if not cp.all((score[:,1]<1.e-7)&(score[:,3]==0.)).item():raise ArithmeticError(('joint model',down(score[:2])))
            rec.update(max_error=cp.max(score[:,1]).item())
            if control:
                count=int(cp.prod(dims,dtype=cp.int64).item());buf=empty(count)
                K('treeCheck',((count+127)//128,),128,*prefix,count,paths,energy,real,buf,1)
                pulse()
                val=cp.min(buf)
                if not ((val<=energy[0]+1.e-8)&(val+1.e-8>=rec['lower'])&
                        (val+1.e-8>=cp.max(cp.asarray(dual['dual'])))).item():raise ArithmeticError('brute')
                rec.update(brute=val.item(),brute_count=count);row['control']=rec
                if method=='look':rec['excess_by_depth']=plan.audit(buf)
            else:
                sel=cp.empty(a.accept,cp.int32);num=cp.zeros(2,cp.int32)
                K('treeSpread',(1,),1,real,rows,a.accept,a.distance,sel,num)
                if num[1].item()!=a.accept:raise ValueError('insufficient tuples')
                dest[arm::2]=real[sel]
                rec.update(spread=down(num),indices=down(sel),chosen=down(real[sel]),
                    verified_prior=down(score[sel]),ranked=down(real),details=down(score))
                row['catalogue']=rec
            del plan
        row['wall_s']=time.monotonic()-t0
        doc['groups'].append(row)
        print('selection',arm,row['catalogue']['verified_prior'][0],row['catalogue']['chosen'][0],flush=True)
    z=cp.repeat(v,len(dest),axis=0);z[::2,51]=0.;z[1::2,51]=1.
    doc.update(endpoints=down(dest))
    return finish(opt,mod,z,dest,g,use,base,doc,a)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True)
    p.add_argument('--source',default='runs/r6arc02.json')
    p.add_argument('--node',type=int,default=0)
    p.add_argument('--tangent',type=int,default=1)
    p.add_argument('--order',type=int,nargs=6,default=[5,1,3,6,4,2])
    p.add_argument('--weight',type=float,nargs=4,default=[.9,1.2,1.45,1.1])
    p.add_argument('--method',nargs=2,choices=['graph','suffix','sets','look'],default=['graph','graph'])
    for key,x in [('width',87),('force',0),('changes',3),('high',6),('distance',2),('accept',16),('sweeps',14),
                  ('stages',4),('corrections',4),('steps',35),('polish',59),('keep',5)]:p.add_argument('--'+key,type=int,default=x)
    for key,x in [('ridge',.00004),('price',.00004),('radius',1.85),('scale',1.3)]:p.add_argument('--'+key,type=float,default=x)
    p.add_argument('--dry',action='store_true')
    a=p.parse_args()
    a.radau=True;a.rule=(5,5,9)
    if Path(a.out).exists():raise FileExistsError(a.out)
    if set(a.order)!=set(range(1,7)) or a.force not in range(64):raise ValueError('slot order')
    names=('direct six','projected six') if a.method==['graph','graph'] else tuple(a.method)
    L.run(a,search,names)
