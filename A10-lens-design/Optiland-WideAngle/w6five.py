"""Paired five-lens selection. Geometry projections are shared, the eikonal
term only changes nominations. Optical and numerical work is CUDA FP64."""
from pathlib import Path
import argparse,time
from w6gpu import cp,pulse,get,getstate,unpack,read,save,ident,NC,NZ,NV
from w6search import Search,book,MS,SLOTS
from w6opt import Solver,NS,NUMD
from w6dual import NREC,COLS
from w6tri import BCOLS

class Five(Search):
    def __init__(self):
        Solver.__init__(self,guide=True,extra=('w6glass.cuh','w6dual.cuh','w6beam.cuh','../o6cross.cuh','w6five.cuh'))
        self.K('setguide',(1,),1,0)
    def solve(self,key,a,doc):
        row,=[r for r in read(a.eik)['experiments'] if r['source']==key and r['grid'][0]==16]
        gram=cp.asarray(row['gram'],cp.float64)
        if gram.shape!=(4,3,9,9):raise ValueError('gram')
        names,cat=book();n=len(names)
        s,_=self.init([getstate(key)])
        ok=cp.empty(n,cp.int32)
        self.K('usable',((n+127)//128,),128,cat,n,ok,int(a.extended))
        filters=cp.empty((1,3),cp.int32)
        self.K('filters',(1,3),1,s,cat,n,filters)
        hits=filters.get().tolist()[0]
        if any(i<0 for i in hits):raise ValueError('unrealizable filters')
        Q,X,C0,dual0,st0,fail=self.response(s,a.ridge,a.price,0,retain=True)
        H,G,B,cross,ref=self.unreduced
        active,Xa,Ca,Ua,st,err=self.response(s,a.ridge,a.price,a.active)
        if fail.item() or err.item():raise ValueError('bad trace')
        D=cp.empty((5,n,6))
        self.K('deltaBook',((n+127)//128,5),128,s,cat,n,1.,D)
        P=cp.empty((5,7,7));piv=cp.empty(5)
        self.K('wfProfile',(5,),1,active,a.deposit,P,piv)
        if cp.any(piv<=0).item():raise ValueError('bad profile')
        k=a.width
        features=cp.empty((5,k,6));labels=cp.empty((5,k),cp.int32)
        self.mod.get_function('wfSupport')((5,),(128,),(active,P,D,ok,cp.int32(n),cp.int32(k),labels,features),shared_mem=n*24)
        pulse()
        if cp.any(labels<0).item():raise ValueError('support')
        doc['profiles'].append(dict(anchor=key,pivots=get(piv),support=labels.get().tolist(),active=get(st[0]),gram_zero=row['rms_delta_opd_nm']))
        N=k**3;count=a.count
        print('five',key,k,get(st[0]),get(piv),flush=True)
        for label,kappa in [('base',0.),('spectral',a.weight)]:
            start=time.monotonic()
            P=cp.empty_like(active);E=cp.empty_like(active)
            self.K('wfMetric',((MS*MS+127)//128,),128,gram,active,kappa,P,E)
            table=cp.empty((5,5,k,k));cnt=cp.empty((5,k),cp.int32)
            self.K('wfPair',(25,),128,P,features,a.mask,k,table,cnt)
            order=cp.asarray([SLOTS.index(int(i)-1) for i in a.order],cp.int32)
            cost=cp.empty(N);arg=cp.empty((N,5),cp.int32)
            for off in range(0,N,6144):
                self.K('wfSolve',(min(N-off,6144),),128,table,cnt,order,k,off,a.changes,cost,arg)
                pulse()
            selected=cp.empty((count,2));ids=cp.empty((count,5),cp.int32)
            bad=cp.zeros(1,cp.int32);rec=cp.empty((count,3))
            self.K('wfSelect',(1,),128,cost,arg,labels,k,count,a.distance,ids,selected,bad)
            pulse()
            if bad.item():raise ValueError('insufficient minima')
            self.K('wfReplay',(count,),1,ids,D,n,active,E,kappa,selected,rec)
            if not cp.all(cp.isfinite(rec)&(rec[:,2:]<2.e-11)).item():raise ValueError(('contraction',get(rec[0])))
            pulse(force=True)
            end=time.monotonic()
            localH=cp.empty((count,NZ+1,NZ));localG=cp.empty((count,NC,NZ));localC=cp.empty((count,NS,NC))
            lm=cp.empty(count);delta=cp.empty((count,MS));bad=cp.empty(count,cp.int32);err2=cp.empty(count)
            steps=cp.empty((count,NUMD,NZ+NC+8));cuts=cp.empty((count,MS))
            rows=cp.empty((count,NREC));which=cp.empty(a.keep,cp.int32);stats=cp.empty(2);out=cp.empty((a.keep,NV))
            self.K('onPrefix',(count,),128,ids,D,n,active,H,G,B,cross,ref,selected,localH,localG,localC,lm,delta,bad,err2)
            self.K('solve',(count,NUMD),128,localH,localG,localC,bad,lm,steps)
            self.K('makecut',(count,),128,selected,H,G,C0,Q,X,delta,steps,count,1,count,0,cuts,rows)
            self.K('checkBeam',(1,),256,ids,rows,err2,count,a.keep,1,which,stats)
            self.K('beamState',(a.keep,),1,s,ids,which,cat,steps,out)
            pulse(force=True)
            idx=which.get().tolist()
            res=dict(anchor=key,arm=label,profile_weight=kappa,tested_upper=k**5,support_width=k,
                     contraction_seconds=end-start,stage_seconds=time.monotonic()-start,
                     predictors=rec.get().tolist(),ids=ids.get().tolist(),qp_passes_and_max_metric_error=get(stats),indices=idx,
                     qp=rows.get().tolist())
            doc['diagnostics'].append(res)
            print('head',key,label,get(rec[0]),get(stats),idx,flush=True)
            for j,i in enumerate(idx):
                if i<0:continue
                gs=[None]*8
                for pos,code in zip((0,2,7),hits):gs[pos]=names[code]
                for pos,code in zip(SLOTS,ids[i].get().tolist()):gs[pos]=names[code]
                prediction=dict(zip(BCOLS,get(rows[i])))
                doc['proposals'].append(dict(arm=label,anchor=key,glass=gs,prediction=prediction,rank=i,
                     schur=unpack(get(out[j]))))
                if not j:print('real',gs,prediction['predicted'],flush=True)
def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    if len(a.order)!=5 or set(a.order)!=set('24567'):raise ValueError('expected permutation of 24567')
    if not (8<=a.width<=64 and 1<=a.count<=512 and 1<=a.keep<=32 and a.keep<=a.count):raise ValueError('quota')
    doc=dict(params=vars(a),official=False,device=ident(),profiles=[],diagnostics=[],proposals=[],
      predictors='nominal fixed contact, frozen eikonal variance mum2, cost reconstruction abs',
      qp_fields=BCOLS,order='physical slots 1 based, mask bits = E2 E4 E5 E6 E7')
    t=time.monotonic()
    engine=Five()
    for key in a.source:
        engine.solve(key,a,doc)
        doc['elapsed']=time.monotonic()-t
        save(a.out,doc)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',nargs='+',default=['Ch8','KWp3'])
    p.add_argument('--eik',default='runs/w6eik1.json')
    p.add_argument('--active',type=int,choices=(0,1,2),default=1)
    p.add_argument('--ridge',type=float,default=3.e-7)
    p.add_argument('--price',type=float,default=2.e-7)
    p.add_argument('--deposit',type=float,default=.035)
    p.add_argument('--weight',type=float,default=.000003)
    p.add_argument('--order',default='45726')
    p.add_argument('--mask',type=int,default=0)
    p.add_argument('--changes',type=int,choices=range(6),default=2)
    p.add_argument('--distance',type=int,choices=range(1,4),default=1)
    p.add_argument('--extended',action='store_true')
    p.add_argument('--width',type=int,default=48)
    p.add_argument('--count',type=int,default=96)
    p.add_argument('--keep',type=int,default=8)
    p.add_argument('--out',required=True)
    main(p.parse_args())
