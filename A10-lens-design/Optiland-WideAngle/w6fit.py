"""Finite nonlinear comparison after w6border. Fixed quotas and GPU ranking.
Each reference candidate is distributed from its own model response. If the
initial proposal is repeated by two selectors it is counted twice in both
the work budget and the report. All dense tests are separate from the merit
used to generate the search direction.
"""
import argparse,time
from pathlib import Path
from w6gpu import cp,pulse,save,read,ident,upload,get,unpack,getstate,flat,NV,QKEYS
from w6pull import Pull
from w6opt import Solver
from w6morse import maximum,host
from w6blank import adapt,controls
from w6guide import probe,dumpq
from w6search import book
class Fit(Pull):
    def __init__(self,mode,order,rim):
        self.mode=mode
        change=(lambda src:adapt(src,controls(mode))) if mode!='original' else None
        Solver.__init__(self,order,rim,guide=True,extra=('w6pixel.cuh',),adapt=change)
    def assess(self,states,bq,grids):
        n=len(states)
        raw=cp.zeros((n,len(grids),9))
        failed=cp.zeros((n,len(grids)),cp.int32)
        for i in range(n):
            for j,g in enumerate(grids):
                raw[i,j],_,_,_=self.image(states[i:i+1],g,failed[i,j:j+1],False)
        valid=(bq[:,11]==0.)&(bq[:,10]>=-1.e-7)&(bq[:,12]>0.)
        valid&=cp.all(failed==0,axis=1)&cp.all(cp.isfinite(raw),axis=(1,2))
        score=cp.where(valid,raw[:,0,0],1.e30)
        idx=cp.where(cp.any(valid),cp.argmin(score),-1)
        pulse()
        return dict(grid=grids,values=host(cp.where(cp.isfinite(raw),raw,-1.)),
                    failures=host(failed),ok=host(valid),winner=int(idx.item()))
    def check(self,seeds,columns,names,cat):
        if any(c[2]==c[3] for c in columns):raise ValueError('duplicate material at E3/E4')
        ids=cp.asarray([[names.index(x) for x in c] for c in columns],cp.int32)
        exact=cat[ids]
        delta=cp.concatenate((seeds[:,37:61].reshape(-1,8,3),seeds[:,61:85].reshape(-1,8,3)),axis=2)-exact
        if not cp.all(cp.abs(delta)<1.e-11).item():raise ValueError(('catalogue',maximum(delta)))
    def compare(self,a,work,tab,doc):
        t0=time.monotonic()
        x=upload(flat([v['state'] for v in work])).reshape(len(work),NV)
        self.check(x,[v['glass'] for v in work],*tab)
        q,_=probe(self,x,0)
        block=dict(initial=dumpq(q),sources=[{k:v for k,v in w.items() if k!='state'} for w in work])
        print('input',[(w['arm'],w['mode'],w['index']) for w in work],q[:,8].get().tolist(),flush=True)
        if a.warm:
            self.K('setguide',(1,),1,a.guide)
            _,_,l=self.epoch(x,a.warm,a.limit,1.e-6,1.e-10)
            t,_=probe(self,x,0)
            block.update(intermediate=dumpq(t),warm_end=host(l[-1]))
        best,bq,log=self.epoch(x,a.polish,a.limit,3.e-8,1.e-13)
        self.check(best,[v['glass'] for v in work],*tab)
        r=self.report(x,best,bq,log)
        block['evaluations']=r['per_state']
        block['active_history']=r['history_keys']
        for row in r['rows']:
            if not a.history:
                row['last_step']=row.pop('history')[-1]
        block.update(rows=r['rows'],pilot_winner=r['winner'])
        if a.grids:
            dense=self.assess(best,bq,a.grids)
            block['dense']=dense
            print('dense',dense['winner'],[(p[0][0],ok) for p,ok in zip(dense['values'],dense['ok'])],flush=True)
        else:print('pilot',r['winner'],host(bq[:,8]),flush=True)
        block.update(wall=time.monotonic()-t0)
        doc['runs'].append(block)
        return best,bq,block
def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    src=read(a.source)
    if src['params']['portion']!=1.:raise ValueError('Only real glass tuples')
    t0=time.monotonic()
    profile=read(src['params']['matrix'])['params']['profile']
    eng=Fit(profile,tuple(a.order),a.rim)
    tab=book()
    doc=dict(params=vars(a),profile=profile,device=ident(),official=False,arms=a.arms,runs=[])
    print('fit',doc,flush=True)
    # Duplicate quota per arm and selector. CPU handles indices only, no
    # merit computation or host-side re-ranking.
    roster=[]
    for i in range(a.start,a.start+a.count):
        for mode in a.groups:
            packet=[]
            for arm in a.arms:
                pool=src['arms'][arm]['offers'][mode]
                if len(pool)>i:packet.append(dict(pool[i],arm=arm,mode=mode,index=i))
            if len(packet)==len(a.arms):roster.extend(packet)
    if not roster:raise ValueError('empty proposal set')
    values=[]
    for off in range(0,len(roster),a.batch):
        work=roster[off:off+a.batch]
        _,bq,block=eng.compare(a,work,tab,doc)
        vals=cp.where(bq[:,11]==0.,bq[:,8],1.e20)
        if a.grids:
            v=block['dense']
            vals=cp.where(cp.asarray(v['ok']),cp.asarray(v['values'])[:,0,0],1.e20)
        values.append(vals)
        quality=cp.concatenate(values)
        doc['summary']={}
        for j,name in enumerate(a.arms):
            view=quality[j::len(a.arms)]
            if not len(view):continue
            ix=int(cp.argmin(view).item())
            info=dict(trials=len(view),passes=host(cp.sum(view<1.e10)),best=host(cp.min(view)))
            if info['passes']:
                k=j+ix*len(a.arms)
                b=doc['runs'][k//a.batch];u=k%a.batch
                row=b['rows'][u]
                payload=dict(row['best'],source=a.out,mode=roster[k]['mode'],glass=roster[k]['glass'],
                  quality=row['feasible_quality'],stop_surface=5,physical_stop=True,air34=False)
                if a.grids:payload.update(direct=b['dense']['values'][u],grids=a.grids)
                dest=Path(a.out).with_suffix('.'+name+'.json')
                save(dest,payload)
                info.update(file=str(dest),index=k,mode=roster[k]['mode'],glass=payload['glass'])
            doc['summary'][name]=info
        doc['wall_s']=time.monotonic()-t0
        print('best',doc['summary'],flush=True)
        save(a.out,doc)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='runs/w6border1.json')
    p.add_argument('--out',required=True)
    p.add_argument('--arms',nargs='+',default=['lagrange','gn'])
    p.add_argument('--groups',nargs='+',default=['pilot','switch_adjusted','active_change','raw_schur'])
    p.add_argument('--order',nargs=4,type=int,default=[7,9,6,8])
    p.add_argument('--rim',type=int,default=16)
    p.add_argument('--guide',type=int,default=0)
    p.add_argument('--limit',type=float,default=.35)
    p.add_argument('--warm',type=int,default=6)
    p.add_argument('--polish',type=int,default=25)
    p.add_argument('--count',type=int,default=2)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--grids',type=int,nargs='*',default=[256])
    p.add_argument('--history',action='store_true')
    main(p.parse_args())
