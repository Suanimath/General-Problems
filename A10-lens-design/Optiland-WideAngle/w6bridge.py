"""Adaptive glass homotopy with a one-sided geometric defect estimate.
All scoring, corrections, acceptance and progress control use GPU FP64.
"""
from pathlib import Path
import argparse,time
from w6gpu import cp,pulse,getstate,save,ident,get,unpack,NV,NZ,NC
from w6opt import Solver
from w6guide import probe,dumpq
from w6search import book,SLOTS
from w6conditional import Conditional
def rates(src):
    for p,q in (('int n,int left,int steps,','int n,const double*fract,int steps,'),
                ('+(t-1)%6]/left','+(t-1)%6]*fract[b]'),
                ('catalog[m],1./left','catalog[m],fract[b]'),
                ('?radius*tab[6*','?fmin(radius,fract[b+gridDim.x])*tab[6*')):
        if src.count(p)!=1:raise RuntimeError(p)
        src=src.replace(p,q)
    return src
class Engine(Conditional):
    def __init__(self):
        Solver.__init__(self,guide=True,extra=('w6glass.cuh','w6pool.cuh','w6path.cuh','w6conditional.cuh',
                                              'w6bridge.cuh'),adapt=rates)
        self.labels,self.cat=book()
def run(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    t=time.monotonic()
    eng=Engine()
    base=getstate(a.source)
    x,_=eng.init([base])
    b=len(a.glass)
    s=cp.repeat(x,b,axis=0)
    pos=SLOTS.index(a.position)
    locks=[[eng.labels.index(key) if j==pos else eng.labels.index(base['glass'][k]) if k in a.fixed else -1
           for j,k in enumerate(SLOTS)] for key in a.glass]
    fix=cp.asarray(locks,cp.int32)
    doc=dict(device=ident(),params=vars(a),official=False,material_relaxation=True,slots=SLOTS,
             labels=eng.labels,locks=locks,
             fields='start reached proposed fraction rate take advances retries stall current lift lift_slack lift_bad corrected corrected_slack corrected_bad'.split(),
             terminal_fields='progress stalled error_n error_abs'.split(),stages=[])
    print('bridge',a,flush=True)
    mode=cp.zeros((b,NZ+9))
    f=cp.empty(2*b)
    if a.resume:
        src=getstate(a.resume)
        if src['params']['source']!=a.source or src['locks']!=locks or src['labels']!=eng.labels:
            raise ValueError('different anchor, targets or glass order')
        row=src['stages'][a.checkpoint]
        s,_=eng.init(row['points'])
        start_at=cp.asarray(row['motion'],cp.float64)[:,1].copy()
        doc['previous_progress']=start_at.get().tolist()
    story=cp.empty((b,16));curved=cp.empty(b);cor=cp.empty_like(s)
    for j in range(a.bound):
        eng.K('setguide',(1,),1,a.guide)
        _,_,q0=eng.evaluate(s)
        if not j and a.resume:mode[:,0]=start_at
        eng.K('prepareBridge',(1,),b,mode,q0,a.rate if not j else 0.,f,a.growth)
        v=s.copy()
        transport=eng.realize(v,fix,a,f)
        raw=v.copy()
        eng.K('curveBridge',(1,),b,mode,v,cor)
        _,_,q1=eng.evaluate(v)
        _,_,q2=eng.evaluate(cor)
        eng.K('chooseBridge',(1,),b,q1,q2,cor,v,a.bend,curved)
        _,_,q3=eng.evaluate(v)
        _,_,h=eng.epoch(v,a.steps,a.limit,a.ridge,1.e-12)
        _,_,q4=eng.evaluate(v)
        live=cp.zeros(1,cp.int32)
        eng.K('takeBridge',(1,),b,mode,raw,s,v,q4,q3,a.maxstep,a.ceiling,a.tol,story,live)
        q,check=probe(eng,s,0)
        row=dict(motion=story.get().tolist(),curved=curved.get().tolist(),physical=dumpq(q),checks=check,
                 lift=transport['lift'],FW=transport['FW'],geometry=h[-1].get().tolist(),
                 points=[unpack(get(y)) for y in s])
        doc['stages'].append(row);doc['wall_s']=time.monotonic()-t
        print('step',j,[(r[1],r[7],p['proxy'],p['slack']) for r,p in zip(row['motion'],row['physical'])],flush=True)
        if not j%3:save(a.out,doc)
        if not live.item():break
    eng.K('setguide',(1,),1,0)
    best,bq,h=eng.epoch(s,a.polish,.48,2.e-7,1.e-13)
    result=eng.report(s,best,bq,h)
    terminal=cp.empty((b,4))
    eng.K('reportBridge',(1,),b,mode,s,eng.cat,fix,terminal)
    doc['terminal']=terminal.get().tolist()
    for i,r in enumerate(result['rows']):
        gl=list(base['glass'])
        for k in SLOTS:gl[k]=None
        for k in a.fixed:gl[k]=base['glass'][k]
        if cp.all(terminal[i,2:]==0.).item():gl[a.position]=a.glass[i]
        row=dict(r['last'],source=a.out,quality=r['quality'],glass=gl,material_relaxation=True)
        print('endpoint',i,doc['terminal'][i],r['quality']['proxy'],r['quality']['slack'],flush=True)
        out=Path(a.out).with_suffix('.p'+str(i)+'.json')
        if out.exists():raise FileExistsError(out)
        save(out,row)
    doc.update(finish=result,wall_s=time.monotonic()-t)
    save(a.out,doc)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='KWp3')
    p.add_argument('--resume')
    p.add_argument('--checkpoint',type=int,default=-1)
    p.add_argument('--growth',type=float,default=0.,help='upper bound on FW radius per unit target progress, zero reverts to fixed radius')
    p.add_argument('--position',type=int,choices=SLOTS,default=4)
    p.add_argument('--glass',nargs='+',default=['MISC:Rubin-grey','MISC:Rubin-lowiron','MISC:Rubin-bronze'])
    p.add_argument('--fixed',nargs='*',type=int,choices=SLOTS,default=[])
    p.add_argument('--steps',type=int,default=4)
    p.add_argument('--bound',type=int,default=60)
    p.add_argument('--polish',type=int,default=22)
    p.add_argument('--bend',type=int,choices=[0,1],default=1)
    p.add_argument('--guide',type=int,choices=[0,1,2],default=2)
    p.add_argument('--rate',type=float,default=.012)
    p.add_argument('--maxstep',type=float,default=.055)
    p.add_argument('--tol',type=float,default=.00038)
    p.add_argument('--ceiling',type=float,default=.018)
    p.add_argument('--limit',type=float,default=.86)
    p.add_argument('--radius',type=float,default=.12)
    p.add_argument('--ridge',type=float,default=3.e-7)
    p.add_argument('--price',type=float,default=1.e-8)
    p.add_argument('--fw',type=int,default=384)
    p.add_argument('--active',type=int,choices=(0,1,2),default=1)
    p.add_argument('--extended',action='store_true')
    p.add_argument("--out",required=True)
    a=p.parse_args()
    if not(0<a.rate<=1 and 0<a.maxstep<=1 and len(a.glass)<=8 and 0<a.radius<=1 and a.bound>0):raise ValueError()
    run(a)
