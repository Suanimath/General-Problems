"""Nonlinear continuation inside a restricted six-dimensional glass catalogue.
Each intermediate row remains diagnostic-only and keeps its material history.
"""
from pathlib import Path
import argparse,time
from w6gpu import cp,pulse,getstate,save,ident,get,unpack,NV,NZ,NC
from w6opt import Solver,NS,TRIALS,NUMD
from w6guide import probe,dumpq
from w6search import Search,book,SLOTS,MS
STANDARD=['OHARA:FTL8','OHARA:NSL7','OHARA:S-NSL2','OHARA:S-NSL3','SUMITA:K-SKF6','MISC:Rubin-lowiron']

class Conditional(Search):
    def __init__(self):
        Solver.__init__(self,guide=True,extra=('w6glass.cuh','w6pool.cuh','w6path.cuh','w6conditional.cuh'))
        self.K('setguide',(1,),1,0)
        self.labels,self.cat=book()
    def realize(self,s,fixed,a,left):
        b=len(s);n=len(self.labels)
        ok=cp.empty(n,cp.int32)
        self.K('usable',((n+127)//128,),128,self.cat,n,ok,int(a.extended))
        Q,X,C,U,diags,fail=self.response(s,a.ridge,a.price,a.active,retain=True)
        H,G,B,cross,ref=self.unreduced
        table=cp.empty((b,5,n,6));delta=cp.empty((b,MS))
        whole=cp.empty_like(s);info=cp.empty((b,4))
        ids=cp.empty((b,a.fw,5),cp.int32);fractions=cp.empty((b,a.fw))
        self.K('cqbook',((n+127)//128,5,b),128,s,self.cat,n,table)
        self.K('cqtarget',(b,),160,s,self.cat,Q,table,ok,fixed,n,left,a.fw,a.radius,whole,delta,info,ids,fractions)
        pulse()
        con=cp.empty((b,NS,NC))
        st=cp.empty((b,NUMD,NZ+NC+8))
        lm=cp.full(b,a.ridge,dtype=cp.float64)
        self.K('cqlift',(b,),128,B,cross,delta,H,con)
        self.K('solve',(b,NUMD),128,H,G,con,fail,lm,st)
        trial=cp.empty((b*TRIALS,NV))
        self.K('trial',(b,),32,whole,trial,st,a.limit)
        _,cm,qm=self.evaluate(whole)
        _,ct,qt=self.evaluate(trial)
        log=cp.empty((b,10))
        self.K('selectmove',(b,),1,whole,trial,qm,qt,cm,ct,st,fail,s,log)
        pulse(force=True)
        return dict(counts=diags.get().tolist(),FW=info.get().tolist(),vertices=ids.get().tolist(),
               fractions=fractions.get().tolist(),delta=delta.get().tolist(),lift=log.get().tolist(),
               failed=fail.get().tolist())

def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    start=time.monotonic()
    solver=Conditional()
    base=getstate(a.source)
    n=len(a.glass)
    s0,_=solver.init([base])
    s=cp.broadcast_to(s0,(n,NV)).copy()
    if a.position not in SLOTS:raise ValueError(a.position)
    pos=SLOTS.index(a.position)
    locks=[[solver.labels.index(x) if j==pos else
            solver.labels.index(base['glass'][k]) if k in a.fixed else -1
            for j,k in enumerate(SLOTS)] for x in a.glass]
    fixed=cp.asarray(locks,cp.int32)
    doc=dict(device=ident(),params=vars(a),official=False,material_relaxation=True,
             positions=SLOTS,names=solver.labels,locks=locks,stages=[],
             FW='before after gap offset_error',diag='active min_pivot base_step_error',
             lift='direct direct_slack predicted slack choice maxstep primal complementarity stationarity bad')
    print('W6 conditional',doc['device'],a,flush=True)
    for k in range(a.stages):
        row=solver.realize(s,fixed,a,a.stages-k)
        _,_,h=solver.epoch(s,a.steps,a.limit,4.e-7,1.e-12)
        q,test=probe(solver,s,0)
        row.update(complex_otf=dumpq(q),test=test,geometry=h[-1].get().tolist(),
               intermediate=[unpack(get(x)) for x in s])
        doc['stages'].append(row);doc['wall_s']=time.monotonic()-start
        print('free',k,row['failed'],[(x['proxy'],x['slack']) for x in row['complex_otf']],flush=True)
        save(a.out,doc)
    best,bq,h=solver.epoch(s,a.polish,.4,1.e-7,1.e-13)
    result=solver.report(s,best,bq,h)
    doc['finish']=result
    doc['wall_s']=time.monotonic()-start
    for j,v in enumerate(result['rows']):
        glass=list(base.get('glass') or ['MISC:Rubin-grey',None,'MISC:Rubin-grey',None,None,None,None,'MISC:Rubin-grey'])
        for idx,m in zip(SLOTS,locks[j]):glass[idx]=solver.labels[m] if m>=0 else None
        v['glass']=glass
        print('restricted',j,glass,v['quality']['proxy'],v['quality']['slack'],v['feasible_quality']['proxy'],flush=True)
        target=Path(a.out).with_suffix('.partial'+str(j)+'.json')
        if target.exists():raise FileExistsError(target)
        save(target,dict(v['last'],quality=v['quality'],source=a.out,glass=glass,material_relaxation=True))
    save(a.out,doc)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='Ch8')
    p.add_argument('--glass',nargs='+',default=STANDARD)
    p.add_argument('--position',type=int,default=3,help='zero based')
    p.add_argument('--fixed',type=int,nargs='*',default=[])
    p.add_argument('--stages',type=int,default=8)
    p.add_argument('--steps',type=int,default=4)
    p.add_argument('--polish',type=int,default=18)
    p.add_argument('--limit',type=float,default=.48)
    p.add_argument('--radius',type=float,default=.22)
    p.add_argument('--ridge',type=float,default=3.e-7)
    p.add_argument('--price',type=float,default=2.e-7)
    p.add_argument('--fw',type=int,default=256)
    p.add_argument('--active',type=int,choices=(0,1,2),default=1)
    p.add_argument('--extended',action='store_true')
    p.add_argument('--out',required=True)
    a=p.parse_args()
    if not (0<=a.radius<=1 and 0<len(a.glass)<=12 and 0<a.fw<=2048):raise ValueError(a)
    main(a)
