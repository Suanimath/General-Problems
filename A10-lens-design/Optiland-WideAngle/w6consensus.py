"""Discrete material coordination on the four- and five-position problem.
Projections, trial selection, geometry adaptation and verification run on CUDA.
Use w6path.py or w6guide.py for nonlinear trials on the resulting pools.
"""
import argparse,time
from pathlib import Path
from w6gpu import get,save,getstate,ident,pulse,unpack,cp,NV,NC,NZ,NY
from w6opt import Solver,NS,NUMD
from w6search import Search,book,MS,SLOTS
from w6dual import NREC,COLS
KEYS='walker iteration fixed_active'.split()+COLS[3:]
MEASURES='rho mix relaxation min_pivot model last primal2 moves'.split()
class Consensus(Search):
    def __init__(self):
        Solver.__init__(self,extra=('w6glass.cuh','w6dual.cuh','w6beam.cuh','w6consensus.cuh'),guide=True)
        self.K('setguide',(1,),1,0)

    def run(self,key,a,doc):
        names,cat=book()
        n=len(names)
        s,_=self.init([getstate(key)])
        ok=cp.empty(n,cp.int32)
        self.K('usable',((n+127)//128,),128,cat,n,ok,int(a.extended))
        filters=cp.empty((1,3),cp.int32)
        self.K('filters',(1,3),1,s,cat,n,filters)
        hits=filters.get().tolist()[0]
        if any(i<0 for i in hits):raise ValueError('Unrealized filter')
        Q,X,C0,dual0,st0,fail=self.response(s,a.ridge,a.price,0,retain=True)
        H,G,B,cross,ref=self.unreduced
        active,Xa,Ca,Ua,st,err=self.response(s,a.ridge,a.price,a.active)
        counts=cp.empty(2)
        self.K('census',(1,),256,ok,n,fail,1,counts)
        valid,errors=get(counts)
        if errors or err.get().tolist()[0]:raise ValueError('Untraceable columns')
        qkey=get(st[0])
        print('W6 proximal',key,valid,qkey,flush=True)
        D=cp.empty((5,n,6));tab=cp.empty((5,n,2))
        self.K('deltaBook',((n+127)//128,5),128,s,cat,n,1.,D)
        self.K('acTable',((n+127)//128,5),128,active,D,n,tab)
        e4=[getstate(key)['glass'][3]] if a.e4==['internal'] else a.e4
        chosen=getstate(key).get('glass')
        lockrows=[[names.index(chosen[k]) if k in a.freeze else
                names.index(x) if x!='*' and k==3 else -1 for k in SLOTS] for x in e4]
        locks=cp.asarray(lockrows,cp.int32)
        if cp.any((locks>=0)&(ok[cp.maximum(locks,0)]==0)).item():
            raise ValueError(('inactive or duplicated row in lock',lockrows))
        count=a.width
        for cd in a.arms:
            pulse()
            t0=time.monotonic()
            ids=cp.empty((count,5),cp.int32)
            selected=cp.empty((count,2))
            track=cp.empty((count,8))
            for off in range(0,count,64):
                self.K('acBatch',(min(count-off,64),),160,active,D,tab,ok,n,off,a.steps,
                       a.seed,a.rho,a.relax,cd,a.changes,locks,len(locks),ids,selected,track)
                pulse()
            pulse(force=True)
            dt=time.monotonic()-t0
            lh=cp.empty((count,NZ+1,NZ))
            lg=cp.empty((count,NC,NZ))
            lc=cp.empty((count,NS,NC))
            lm=cp.empty(count)
            delta=cp.empty((count,MS))
            bad=cp.empty(count,cp.int32)
            err2=cp.empty(count)
            steps=cp.empty((count,NUMD,NZ+NC+8))
            cuts=cp.empty((count,MS))
            rows=cp.empty((count,NREC))
            which=cp.empty(a.keep,cp.int32)
            stats=cp.empty(2)
            out=cp.empty((a.keep,NV))
            self.K('onPrefix',(count,),128,ids,D,n,active,H,G,B,cross,ref,selected,
                    lh,lg,lc,lm,delta,bad,err2)
            self.K('solve',(count,NUMD),128,lh,lg,lc,bad,lm,steps)
            self.K('makecut',(count,),128,selected,H,G,C0,Q,X,delta,steps,count,1,count,0,cuts,rows)
            self.K('acValidate',((count+127)//128,),128,selected,rows,err2,count)
            self.K('checkBeam',(1,),256,ids,rows,err2,count,a.keep,int(not a.no_diversity),which,stats)
            self.K('beamState',(a.keep,),1,s,ids,which,cat,steps,out)
            pulse(force=True)
            idx=which.get().tolist()
            tag=['proximal','parallel block'][cd]
            rec=dict(anchor=key,arm=tag,eligible=valid,active_info=qkey,locks=lockrows,
               qp_passes_and_max_metric_error=get(stats),winner_indices=idx,
               records=track.get().tolist(),diagnostic_fields=MEASURES,
               proposal_fields=KEYS,geometry_budget=count,proposed_ids=ids.get().tolist(),
               projection_wall_s=dt,arm_wall_s=time.monotonic()-t0)
            doc['diagnostics'].append(rec)
            print('W6 terminal',key,tag,get(stats),idx,flush=True)
            for j,i in enumerate(idx):
                if i<0:continue
                codes=ids[i].get().tolist()
                glass=[None]*8
                for pos,gid in zip((0,2,7),hits):glass[pos]=names[gid]
                for pos,gid in zip(SLOTS,codes):glass[pos]=names[gid]
                prediction=dict(zip(KEYS,get(rows[i])))
                print('real',key,tag,glass,prediction['predicted'],flush=True)
                doc['proposals'].append(dict(anchor=key,arm=tag,glass=glass,prediction=prediction,
                                          schur=unpack(get(out[j]))))
            save(a.out,doc)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',nargs='+',default=['KWp3','Ch8','zP1'])
    p.add_argument('--width',type=int,default=256)
    p.add_argument('--steps',type=int,default=48)
    p.add_argument('--keep',type=int,default=8)
    p.add_argument('--seed',type=int,default=641)
    p.add_argument('--changes',type=int,default=1)
    p.add_argument('--rho',type=float,default=.24)
    p.add_argument('--relax',type=float,default=0.)
    p.add_argument('--ridge',type=float,default=3.e-7)
    p.add_argument('--price',type=float,default=2.e-7)
    p.add_argument('--e4',nargs='+',default=['*'])
    p.add_argument('--freeze',nargs='+',type=int,choices=SLOTS,default=[],help='Zero-based material slots on each anchor')
    p.add_argument('--active',type=int,choices=(0,1,2),default=1)
    p.add_argument('--arms',type=int,nargs='+',choices=(0,1),default=[0,1])
    p.add_argument('--extended',action='store_true')
    p.add_argument('--no-diversity',action='store_true')
    p.add_argument('--out',required=True)
    a=p.parse_args()
    if Path(a.out).exists():raise FileExistsError(a.out)
    if not(0<a.keep<=a.width<=1024 and 0<a.steps<=256 and 0<=a.changes<=5 and a.rho>0.):raise ValueError()
    t0=time.monotonic()
    doc=dict(options=vars(a),device=ident(),official=False,diagnostics=[],proposals=[])
    print('W6 consensus',doc,flush=True)
    eng=Consensus()
    for key in a.source:
        eng.run(key,a,doc)
        doc['wall_s']=time.monotonic()-t0
        save(a.out,doc)
if __name__=='__main__':main()
