"""Rank real five-glass endpoints with real-ray nonlinear defect corrections.
Use a single lens stencil for a whole pool. Host launches GPUQ jobs only.
"""
from pathlib import Path
import argparse,time
from w6gpu import cp,ident,save,read,getstate,unpack,get,pulse,NY,NZ,NC,NV
from w6opt import Solver,TRIALS,NUMD,NS,LOGS
from w6search import Search,book,MS,SLOTS
from w6dual import NREC
from w6tri import BCOLS
class Defect(Search):
    def __init__(self):
        Solver.__init__(self,extra=('w6glass.cuh','w6dual.cuh','w6beam.cuh','w6defect.cuh'),guide=True)
        self.K('setguide',(1,),1,0)
        self.names,self.cat=book()
    def stencil(self,x):
        data=super().stencil(x)
        self.baseJ=data[3]
        return data
    def subset(self,start,states,G0,rows,ranks,reports,a):
        b=len(states);K=self.K
        H=cp.empty((b,NZ+1,NZ));G=cp.empty((b,NC,NZ));J=cp.empty((b,NZ,self.nr))
        K('dfWarp',(NZ,b),256,start,states,self.baseJ,G0,J,G)
        pad_q=cp.empty((b,NS,NY));pad_c=cp.empty((b,NS,NC))
        bestq=cp.empty((b,NY));best=states.copy()
        lm=cp.empty(b);log=cp.empty((b,LOGS))
        st=cp.empty((b,NUMD,NZ+NC+8))
        tmp=cp.empty((b*TRIALS,NV));fail=cp.empty(b,cp.int32)
        K('reset0',(b,),1,bestq,lm,a.ridge)
        r,c,q=self.evaluate(states)
        for j in range(a.steps):
            K('dfPack',(b,),128,q,c,pad_q,pad_c,fail)
            K('dfNormal',(NZ,NZ+1,b),128,r,J,H)
            K('solve',(b,NUMD),128,H,G,pad_c,fail,lm,st)
            K('trial',(b,),32,states,tmp,st,a.limit)
            _,d,p=self.evaluate(tmp)
            old=states.copy()
            K('select0',(b,),1,states,tmp,pad_q,pad_c,p,d,st,fail,a.limit,lm,log,best,bestq,2.e-9)
            new_r,new_c,new_q=self.evaluate(states)
            K('dfSecant',((self.nr+NC+127)//128,b),128,old,states,r,new_r,c,new_c,q,new_q,a.update,J,G)
            r,c,q=new_r,new_c,new_q
            pulse()
        K('dfRecord',(b,),1,q,c,bestq,best,states,rows,ranks,reports)
        pulse()
    def run(self,base,key,original,opt,a,doc):
        K=self.K
        count=a.count
        rid=original['proposed_ids'][:count]
        if len(rid)!=count:raise ValueError('insufficient pool')
        ids=cp.asarray(rid,cp.int32)
        s,_=self.init([base])
        n=len(self.names)
        f=cp.empty((1,3),cp.int32)
        K('filters',(1,3),1,s,self.cat,n,f)
        hits=f.get().tolist()[0]
        if any(i<0 for i in hits):raise ValueError('filters')
        D=cp.empty((5,n,6));K('deltaBook',((n+127)//128,5),128,s,self.cat,n,1.,D)
        Q,X,C,dual,info,fail=self.response(s,opt['ridge'],opt['price'],0,retain=True)
        H,G,B,cross,ref=self.unreduced
        active,_,_,_,_,err=self.response(s,opt['ridge'],opt['price'],opt['active'])
        if err[0].item() or fail[0].item():raise ValueError('anchor')
        lh=cp.empty((count,NZ+1,NZ));lg=cp.empty((count,NC,NZ));lc=cp.empty((count,NS,NC))
        lm=cp.empty(count);delta=cp.empty((count,MS));bad=cp.empty(count,cp.int32)
        steps=cp.empty((count,NUMD,NZ+NC+8));cuts=cp.empty((count,MS))
        rows=cp.empty((count,NREC));stats=cp.empty(2);err2=cp.empty(count)
        target=cp.empty((count,NV));position=cp.empty(count,cp.int32)
        select=cp.empty((count,2))
        K('dfPick',(count,),1,cp.asarray(original['exact_cost'][:count],cp.float64),select,position)
        K('onPrefix',(count,),128,ids,D,n,active,H,G,B,cross,ref,select,lh,lg,lc,lm,delta,bad,err2)
        K('solve',(count,NUMD),128,lh,lg,lc,bad,lm,steps)
        K('makecut',(count,),128,select,H,G,C,Q,X,delta,steps,count,1,count,0,cuts,rows)
        K('beamState',(count,),1,s,ids,position,self.cat,steps,target)
        pulse(force=True)
        if cp.any(err2>2.e-11).item():raise ValueError(('pool cost mismatch',get(err2[:4])))
        ranks=cp.empty_like(rows);report=cp.empty((count,8))
        start=time.monotonic()
        print('real pool',key,count,'steps',a.steps,flush=True)
        for i in range(0,count,a.batch):
            v=slice(i,i+a.batch)
            self.subset(s,target[v],G,rows[v],ranks[v],report[v],a)
        pulse(force=True)
        row=dict(key=key,proposed_ids=rid,elapsed=time.monotonic()-start,
              probes=report.get().tolist(),binding=original['group'],ranks=[])
        for arm,table in (('linear',rows),('ray',ranks)):
            which=cp.empty(a.keep,cp.int32)
            K('checkBeam',(1,),256,ids,table,err2,count,a.keep,int(a.diverse),which,stats)
            pulse()
            idx=which.get().tolist()
            print('rank',arm,get(stats),idx,get(report[idx[0]]),flush=True)
            row['ranks'].append(dict(arm=arm,stats=get(stats),selected=idx))
            for i in idx:
                if i<0:continue
                glass=[None]*8
                for j,k in zip((0,2,7),hits):glass[j]=self.names[k]
                for j,k in zip(SLOTS,rid[i]):glass[j]=self.names[k]
                doc['proposals'].append(dict(anchor=key,arm=arm,glass=glass,id=i,
                    prediction=dict(zip(BCOLS,get(rows[i]))),repair=get(report[i]),
                    schur=unpack(get(target[i]))))
        doc['runs'].append(row)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--pool',default='runs/w6cross1.json')
    p.add_argument('--blocks',type=int,nargs='+',default=[0])
    p.add_argument('--count',type=int,default=128)
    p.add_argument('--keep',type=int,default=6)
    p.add_argument('--steps',type=int,default=4)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--ridge',type=float,default=2.e-6)
    p.add_argument('--limit',type=float,default=.45)
    p.add_argument('--update',type=float,default=.8)
    p.add_argument('--diverse',action='store_true')
    p.add_argument('--out',required=True)
    a=p.parse_args()
    if Path(a.out).exists():raise FileExistsError(a.out)
    if not (0<a.steps<=32 and 0<a.batch<=32 and 1<=a.keep<=a.count<=256 and 0.<=a.update<=1.):raise ValueError(a)
    pool=read(a.pool)
    start=time.monotonic()
    doc=dict(args=vars(a),device=ident(),official=False,runs=[],proposals=[],
       fields='predicted_qp last_score last_slack sum_violations best_feasible_or_1000 ranking use_best failed'.split(),
       budget='Both sorted from common pool with identical shared data. Each physical trial has steps * (TRIALS+1) + 1 compressed evaluations.',
       line_count=TRIALS)
    mod=Defect()
    for i in a.blocks:
        original=pool['diagnostics'][i];key=original['anchor']
        mod.run(getstate(key),key,original,pool['options'],a,doc)
        doc['wall_s']=time.monotonic()-start
        save(a.out,doc)

