"""CUDA-only five-position search with conditional spectral support planes.
No numerical ranking/reduction is dispatched to host libraries. See W6.md.
"""
import argparse,time
from pathlib import Path
from w6gpu import (get,save,getstate,ident,pulse,unpack,cp,NV,NC,NZ,NY)
from w6opt import Solver,NS,NUMD
from w6search import Search,book,MS,SLOTS
from w6dual import NREC,COLS
ORDERS=((1,0,4,2,3),(4,2,1,3,0),(2,3,4,0,1),(0,3,1,4,2),(3,1,2,0,4))
BCOLS='last_parent last_material fixed_score'.split()+COLS[3:]
class Beam(Search):
    def __init__(self):
        Solver.__init__(self,extra=('w6glass.cuh','w6dual.cuh','w6beam.cuh'),guide=True)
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
        if any(i<0 for i in hits):raise ValueError('Unrealized E1 / E3 / E8')
        Q,X,C0,dual0,st0,fail=self.response(s,a.ridge,a.price,0,retain=True)
        H,G,B,cross,ref=self.unreduced
        active,Xa,Ca,Ua,st,err=self.response(s,a.ridge,a.price,a.active)
        counts=cp.empty(2)
        self.K('census',(1,),256,ok,n,fail,1,counts)
        valid,errors=get(counts)
        if errors or err.get().tolist()[0]:raise ValueError('Untraceable columns')
        qkey=get(st[0])
        print('W6 beam',key,valid,qkey,flush=True)
        D=cp.empty((5,n,6))
        self.K('deltaBook',((n+127)//128,5),128,s,cat,n,1.,D)
        order=cp.asarray(ORDERS[:a.orders],cp.int32)
        R=len(order);width=a.width
        count=R*width
        picks=cp.empty((R,width,n,2),cp.float64)
        diag=cp.empty((R,width,2))
        layer=cp.empty((5,R,2))
        selected=cp.empty((R,width,2))
        remain=cp.zeros((R,width,5),cp.int32)
        for depth in range(5):
            qty=width if depth else 1
            self.K('expandBeam',(qty,R),256,active,D,ok,n,order,depth,width,remain,
                    a.fw,a.cd,int(not a.keep_base),picks,diag)
            self.K('kmin',(R,),256,picks,qty*n,width,selected)
            nxt=cp.empty_like(remain)
            self.K('propagateBeam',(width,R),32,selected,order,depth,width,remain,nxt,layer[depth])
            remain=nxt
            pulse(force=True)
        ids=remain.reshape(count,5)
        # Independently solve all linearized contact problems, without
        # freezing any previously active row.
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
        self.K('checkBeam',(1,),256,ids,rows,err2,count,a.keep,int(not a.no_diversity),which,stats)
        self.K('beamState',(a.keep,),1,s,ids,which,cat,steps,out)
        pulse(force=True)
        idx=which.get().tolist()
        rec=dict(anchor=key,eligible=valid,active_info=qkey,prefix_best_and_last=layer.get().tolist(),
           qp_passes_and_max_metric_error=get(stats),winner_indices=idx,orders=ORDERS[:a.orders],
           prefix_fields=BCOLS,geometry_budget=count,proposed_ids=ids.get().tolist(),
           warm_start_quality=[dict(zip(BCOLS,get(rows[j]))) for j in idx if j>=0])
        doc['diagnostics'].append(rec)
        print('W6 terminal',key,get(stats),idx,flush=True)
        for j,i in enumerate(idx):
            if i<0:continue
            codes=ids[i].get().tolist()
            glass=[None]*8
            for pos,gid in zip((0,2,7),hits):glass[pos]=names[gid]
            for pos,gid in zip(SLOTS,codes):glass[pos]=names[gid]
            prediction=dict(zip(BCOLS,get(rows[i])))
            print('real',key,glass,prediction['predicted'],flush=True)
            doc['proposals'].append(dict(anchor=key,glass=glass,prediction=prediction,
                                      schur=unpack(get(out[j]))))
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',nargs='+',default=['Ch8','KWp3','zP1'])
    p.add_argument('--width',type=int,default=48)
    p.add_argument('--orders',type=int,default=4)
    p.add_argument('--keep',type=int,default=8)
    p.add_argument('--fw',type=int,default=14)
    p.add_argument('--cd',type=int,default=3)
    p.add_argument('--ridge',type=float,default=3.e-7)
    p.add_argument('--price',type=float,default=2.e-7)
    p.add_argument('--active',type=int,choices=(0,1,2),default=1)
    p.add_argument('--extended',action='store_true')
    p.add_argument('--keep-base',action='store_true')
    p.add_argument('--no-diversity',action='store_true')
    p.add_argument('--out',required=True)
    a=p.parse_args()
    if Path(a.out).exists():raise FileExistsError(a.out)
    if not (1<=a.width<=128 and 1<=a.orders<=5 and 1<=a.keep<=32):raise ValueError()
    t0=time.monotonic()
    doc=dict(options=vars(a),device=ident(),official=False,diagnostics=[],proposals=[])
    print('W6 beam',doc,flush=True)
    eng=Beam()
    for key in a.source:
        eng.run(key,a,doc)
        doc['wall_s']=time.monotonic()-t0
        save(a.out,doc)
if __name__=='__main__':main()
