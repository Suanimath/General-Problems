"""Matched finite continuation of a CUDA-ranked five-glass pool."""
from pathlib import Path
import time,argparse
from w6path import PathEngine
from w6gpu import cp,read,save,ident,getstate,get,pulse,QKEYS,NV
from w6guide import dumpq,probe
from w6search import book

def run(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    t=time.monotonic()
    pool=read(a.pool)
    trace=PathEngine()
    labels,cat=book()
    docs=dict(args=vars(a),device=ident(),official=False,results=[],
          path_fields='direct direct_slack after_after_QP slack_after winner max_step primal complementarity stationarity bad'.split(),
          budget=dict(warm_steps=a.steps,stages=a.stages,polish=a.polish,batch=a.keep,
              spectra=3,fields=4,per_predictor_evals=71,per_SQP_step=69,probe_per_stage=1,
              rays_per_eval=12*(trace.np+5+trace.rim)+33))
    for b,key in enumerate(a.source):
        base=getstate(key)
        ref,_=trace.init([base])
        for c,method in enumerate(a.arms):
            epoch=time.monotonic()
            rows=[r for r in pool['proposals'] if r['anchor']==key and r['arm']==method]
            rows=rows[a.offset:a.offset+a.keep]
            if len(rows)!=a.keep:raise ValueError(('insufficient entries',key,method,len(rows)))
            if any(None in r['glass'] for r in rows):raise ValueError('catalogue')
            ids=cp.asarray([[labels.index(x) for x in r['glass']] for r in rows],cp.int32)
            goal=cp.empty((len(rows),NV))
            trace.K('startpool',(len(rows),),1,ref,cat,ids,goal)
            s=cp.broadcast_to(ref,goal.shape).copy()
            rec=dict(anchor=key,method=method,path=[],proposals=rows)
            docs['results'].append(rec)
            print('group',key,method,flush=True)
            for j in range(a.stages):
                trace.K('setguide',(1,),1,a.mode)
                pred=trace.predictor(s,goal,a.stages-j,a.limit,a.ridge)
                _,_,lg=trace.epoch(s,a.steps,a.limit,1.e-6,1.e-10)
                qc,test=probe(trace,s,0)
                rec['path'].append(dict(j=j,predict=pred,quality=dumpq(qc),residual=test,last=lg[-1].get().tolist()))
                docs['wall_s']=time.monotonic()-t
                print('move',j,[(v['proxy'],v['slack']) for v in dumpq(qc)],flush=True)
                save(a.out,docs)
            best,q,h=trace.epoch(s,a.polish,.4,1.e-7,1.e-13)
            rec.update(trace.report(s,best,q,h))
            for row,p in zip(rec['rows'],rows):row['glass']=p['glass']
            rec['wall_s']=time.monotonic()-epoch
            win=rec['winner']
            if win!=-1:
                row=rec['rows'][win]
                proposal=dict(row['best'],source=a.out,glass=row['glass'],quality=row['feasible_quality'],
                       stop_surface=5,physical_stop=True)
                target=Path(a.out).with_suffix('.g'+str(b)+'a'+str(c)+'.json')
                if target.exists():raise FileExistsError(target)
                save(target,proposal)
                print('real',target,win,proposal['quality']['proxy'],proposal['glass'],flush=True)
            docs['wall_s']=time.monotonic()-t
            save(a.out,docs)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',nargs='+',default=['Ch8'])
    p.add_argument('--arms',nargs='+',default=['proximal','parallel block'])
    p.add_argument('--mode',type=int,default=2)
    p.add_argument('--pool',default='runs/w6cons01.json')
    p.add_argument('--keep',type=int,default=5)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--stages',type=int,default=7)
    p.add_argument('--steps',type=int,default=3)
    p.add_argument('--polish',type=int,default=30)
    p.add_argument('--limit',type=float,default=.8)
    p.add_argument('--ridge',type=float,default=3.e-7)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    if not(1<=a.keep<=12 and a.steps>0 and a.stages>0):raise ValueError(a)
    run(a)
