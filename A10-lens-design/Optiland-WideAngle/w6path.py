"""Progressively re-anchor the physical five-glass substitution path.
The ordinary complex OTF over a real catalog is compulsory at the endpoint.
"""
import time,argparse
from pathlib import Path
from w6gpu import cp,ident,pulse,getstate,get,save,NY,NV,NZ,NC,QKEYS
from w6opt import Solver,TRIALS,NUMD
from w6guide import glass_change,dumpq,probe

class PathEngine(Solver):
    def __init__(self):
        super().__init__(guide=True,extra=('w6glass.cuh','w6pool.cuh','w6path.cuh'))

    def predictor(self,s,goal,left,limit,eta):
        b=len(s)
        whole=cp.empty_like(s);tiny=cp.empty_like(s)
        self.K('subdiv',(b,),1,s,goal,left,whole,tiny)
        r,c,q,J,G,H,fail=self.stencil(s)
        u,d,y=self.evaluate(tiny)
        self.K('directional',(b,),256,r,c,u,d,y,fail)
        self.K('normal',(NZ,NZ+1,b),128,r,J,H)
        st=cp.empty((b,NUMD,NZ+NC+8))
        lm=cp.full(b,eta,dtype=cp.float64)
        self.K('solve',(b,NUMD),128,H,G,c,fail,lm,st)
        x=cp.empty((b*TRIALS,NV))
        self.K('trial',(b,),32,whole,x,st,limit)
        _,cm,qm=self.evaluate(whole)
        _,ct,qt=self.evaluate(x)
        log=cp.empty((b,10))
        self.K('selectmove',(b,),1,whole,x,qm,qt,cm,ct,st,fail,s,log)
        pulse()
        return [get(p) for p in log]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',nargs='+',default=['zP1'])
    p.add_argument('--pool',default='runs/w6gs1.json')
    p.add_argument('--steps',type=int,default=4)
    p.add_argument('--stages',type=int,default=8)
    p.add_argument('--polish',type=int,default=22)
    p.add_argument('--modes',type=int,nargs='+',choices=[0,1,2],default=[0,2])
    p.add_argument('--picks',type=int,default=4)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--limit',type=float,default=.8)
    p.add_argument('--ridge',type=float,default=3.e-7)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    if Path(a.out).exists():raise FileExistsError(a.out)
    print('W6 re-anchor',a,ident(),flush=True)
    a.schur=False
    doc=dict(device=ident(),official=False,settings=vars(a),runs=[],
             prediction_fields='before slack_before after slack_after winner max_coordinate primal complementarity stationarity errors'.split())
    start=time.monotonic()
    eng=PathEngine()
    src=[getstate(k) for k in a.source]
    seeds,_=eng.init(src)
    goal,glass=glass_change(eng,seeds,src,a,doc)
    for mode in a.modes:
        s=cp.broadcast_to(seeds,goal.shape).copy()
        rec=dict(mode=mode,path=[])
        doc['runs'].append(rec)
        for j in range(a.stages):
            eng.K('setguide',(1,),1,mode)
            info=eng.predictor(s,goal,a.stages-j,a.limit,a.ridge)
            best,bq,log=eng.epoch(s,a.steps,a.limit,1.e-6,1.e-10)
            qual,check=probe(eng,s,0)
            rec['path'].append(dict(j=j,endpoint=j+1==a.stages,transfer=info,
                   complex_guide_free=dumpq(qual),residual_check=check,last_history=[get(x) for x in log[-1]]))
            doc['wall_s']=time.monotonic()-start
            print('segment',mode,j,[(q['proxy'],q['slack']) for q in dumpq(qual)],flush=True)
            save(a.out,doc)
        best,bq,log=eng.epoch(s,a.polish,.4,1.e-7,1.e-13)
        rec.update(eng.report(s,best,bq,log))
        for row,ids in zip(rec['rows'],glass):row['glass']=ids
        win=rec['winner']
        if win!=-1:
            row=rec['rows'][win]
            lead=dict(row['best'],glass=glass[win],source=a.out,quality=row['feasible_quality'])
            save(Path(a.out).with_suffix('.'+str(mode)+'.json'),lead)
            print('real',mode,win,lead['quality'],flush=True)
        doc['wall_s']=time.monotonic()-start
        save(a.out,doc)

if __name__=='__main__':main()
