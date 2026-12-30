"""Constrained Schur materials search and paired physical continuation.
GPUQ only. Use --profile front for the E2/E3 branch.
"""
import argparse
from pathlib import Path
import time
from w6gpu import cp, pulse, ident, getstate, read, lens, NV,NZ,NY,NC,get,upload,save,flat,QKEYS
from w6opt import Solver,NS,NUMD
MP,MS=30,31
GREY='MISC:Rubin-grey'
SLOTS=(1,3,4,5,6)
ARMS=('direct','response','continuation','front_lift')
COLS=('reduced_score min_predicted_slack min_predicted_mu l1_violation l1_complementarity '
      'predicted_max_move anchor_index triple_index').split()

def book():
    G=read('glass.json')
    A=read('runs/bulk_power.json')['known']
    E=read('excluded.json')
    names=[k for k in G if k in A and k not in E]
    table=upload(flat([G[k]+A[k] for k in names])).reshape(len(names),6)
    return names,table

def triples(profile):
    e4=['OHARA:FTL8']
    e5=['SCHOTT:SF66','SUMITA:K-PSFn1','SUMITA:K-PSFn2']
    e7=['SCHOTT:P-SF68','OHARA:L-BBH2']
    if profile=='small':return [(e4[0],e5[0],e7[0])]
    if profile=='reference':return [(e4[0],e5[0],e7[1])]
    if profile=='extended':
        e4+=['OHARA:S-NSL2','MISC:Vogt-5ppm','OHARA:S-NSL3']
        e7+=['SUMITA:K-PSFn215','OHARA:L-BBH1']
    return [(a,b,c) for a in e4 for b in e5 for c in e7]

class Search(Solver):
    def __init__(self,**kwargs):
        super().__init__(extra=('w6glass.cuh',),**kwargs)

    def calibrate(self):
        keys=['s4ash','KWp3','KTp2','vH7','zP1']
        a,_=self.init([getstate(k) for k in keys])
        r,c,y=self.evaluate(a)
        chk=cp.empty((len(keys),2))
        self.K('rescheck',(len(keys),),256,r,y,chk)
        pulse()
        out={k:dict(zip(QKEYS,get(y[i])),residual_check=get(chk[i])) for i,k in enumerate(keys)}
        for k,s in out.items():
            print('calibrate',k,s['proxy'],s['slack'],s['bad'],s['residual_check'],flush=True)
        return out

    def response(self,states,eta,xi,mode,retain=False):
        b=len(states)
        r,c,q,J,G,H,fail=self.stencil(states)
        lm=cp.full(b,eta,dtype=cp.float64)
        dirs=cp.empty((b,NUMD,NZ+NC+8))
        self.K('solve',(b,NUMD),128,H,G,c,fail,lm,dirs)
        pulse()
        offset=cp.empty((b*MP*2,NV))
        self.K('spectrum',(b,),64,states,offset)
        rr,cc,qq=self.evaluate(offset)
        D=cp.empty((b,MS,self.nr))
        B=cp.empty((b,MS,NC))
        cross=cp.empty((b,MS,NZ))
        self.K('spectJ',(MS,b),256,rr,cc,qq,r,c,D,B,fail)
        self.K('mixed',(NZ,MS,b),128,J,D,cross)
        X=cp.empty_like(cross)
        dual=cp.zeros_like(B)
        info=cp.empty((b,3))
        self.K('response',(b,),64,H,G,B,cross,dirs,mode,X,dual,info)
        R=cp.empty_like(D)
        C=cp.empty_like(B)
        self.K('pushforward',(MS,b),256,J,G,D,B,X,R,C)
        Q=cp.empty((b,MS,MS))
        self.K('metric',(MS,MS,b),128,R,X,dirs,xi,Q)
        if retain:
            self.unreduced=(H,G,B,cross,dirs)
        pulse(force=True)
        return Q,X,C,dual,info,fail

    def match(self,states,model,profile,keep,extended=False):
        b=len(states)
        Q,X,C,dual,info,fail=model
        names,cat=book()
        n=len(names)
        ts=triples(profile)
        tr=cp.asarray([[names.index(k) for k in triple] for triple in ts],dtype=cp.int32)
        m=len(tr)
        ok=cp.empty(n,cp.int32)
        self.K('usable',((n+127)//128,),128,cat,n,ok,int(extended))
        filters=cp.empty((b,3),cp.int32)
        self.K('filters',(b,3),1,states,cat,n,filters)
        counts=cp.empty(2)
        self.K('census',(1,),256,ok,n,fail,b,counts)
        valid,errors=get(counts)
        if errors:raise RuntimeError('Incomplete spectral stencil '+str(fail.get().tolist()))
        terms=cp.empty((b,m,MS+1))
        self.K('fixed3',(m,b),1,cat,tr,states,Q,terms)
        edges=cp.empty((b,m,2*n,13))
        self.K('edges',((2*n+127)//128,m,b),128,cat,ok,n,states,Q,terms,edges)
        top=cp.empty((b*m,n,4,2))
        self.K('pairscan',(n,b*m),128,terms,edges,n,top)
        pulse()
        picks=cp.empty((b,m,keep,2))
        self.K('kmin',(b*m,),256,top,n*4,keep,picks)
        start=cp.empty((b*m*keep,NV));goal=cp.empty_like(start)
        meta=cp.empty((len(start),13))
        self.K('materialize',(keep,m,b),1,cat,tr,states,picks,X,C,dual,start,goal,meta)
        pulse()
        return start,goal,meta,names,ts,valid,filters.get().tolist()

    def optimise(self,start,goal,arm,steps,stages,limit,eta,minimum):
        states=start.copy()
        notes=cp.zeros((stages,len(states),2))
        path=cp.empty((stages,steps,len(states),16))
        t0=time.monotonic()
        for j in range(stages):
            self.K('transport',(len(start),),1,start,goal,states,arm,j,stages,notes[j])
            best,q,log=self.epoch(states,steps,limit,eta if j==0 else minimum,minimum)
            if arm>=2 or j==0:
                saved,quality=best,q
            else:
                self.K('accumulate',(len(start),),1,best,q,saved,quality)
            path[j]=log
        out=self.report(states,saved,quality,path[-1])
        out['wall_s']=time.monotonic()-t0
        out['arm']=ARMS[arm]
        out['steps_per_stage']=steps
        out['stages']=stages
        for i,row in enumerate(out['rows']):
            row['transport']=[get(notes[j,i]) for j in range(stages)]
            row['earlier_steps']=[[get(path[j,k,i]) for k in range(steps)] for j in range(stages-1)]
        return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',nargs='+',default=['zP1'])
    p.add_argument('--profile',choices=['small','reference','front','extended'],default='small')
    p.add_argument('--mode',type=int,choices=[0,1,2],default=1)
    p.add_argument('--extended',action='store_true')
    p.add_argument('--keep',type=int,default=4)
    p.add_argument('--ridge',type=float,default=3.e-7)
    p.add_argument('--price',type=float,default=2.e-7)
    p.add_argument('--arms',type=int,nargs='+',default=[0,1,2,3])
    p.add_argument('--stages',type=int,default=3)
    p.add_argument('--steps',type=int,default=6)
    p.add_argument('--limit',type=float,default=.35)
    p.add_argument('--eta',type=float,default=3.e-6)
    p.add_argument('--minimum',type=float,default=2.e-9)
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--out',required=True)
    p.add_argument('--plan-only',action='store_true')
    args=p.parse_args()
    st=time.monotonic()
    print('W6',vars(args),ident(),flush=True)
    solver=Search()
    cal=solver.calibrate()
    save(args.out,dict(params=vars(args),device=ident(),calibration=cal))
    seeds=[getstate(k) for k in args.source]
    states,_=solver.init(seeds)
    model=solver.response(states,args.ridge,args.price,args.mode)
    start,goal,meta,names,ts,valid,filters=solver.match(states,model,args.profile,args.keep,args.extended)
    candidates=[]
    for i in range(len(start)):
        rec=get(meta[i])
        anchor=args.source[int(rec[11])]
        glass=[None]*8
        for k,index in zip((0,2,7),filters[int(rec[11])]):
            if index!=-1:glass[k]=names[index]
        for k,index in zip(SLOTS,rec[:5]):
            glass[k]=names[int(index)]
        candidates.append(dict(glass=glass,anchor=anchor,prediction=dict(zip(COLS,rec[5:]))))
    info=[get(row) for row in model[-2]]
    data=dict(params=vars(args),device=ident(),calibration=cal,source=args.source,catalog_eligible=valid,
              catalog_records=len(names),triples=ts,diagnostic_keys=['active','pivot','check_base_step'],
              kkt=info,proposals=candidates,proposal_wall_s=time.monotonic()-st,results=[])
    print('proposal',info,candidates[0],flush=True)
    save(args.out,data)
    if args.plan_only:return
    quality=[]
    allrows=[]
    for i in range(0,len(start),args.batch):
        for arm in args.arms:
            s=solver.optimise(start[i:i+args.batch],goal[i:i+args.batch],arm,args.steps,args.stages,
                              args.limit,args.eta,args.minimum)
            s['offset']=i
            for j,row in enumerate(s['rows']):
                row['glass']=candidates[i+j]['glass']
                if None not in row['glass']:
                    allrows.append((len(data['results']),j,row))
                    quality.append([row['feasible_quality'][k] for k in QKEYS])
            data['results'].append(s)
            if quality:
                out=cp.empty(1)
                solver.K('winner',(1,),1,upload(flat(quality)),len(quality),out)
                pulse()
                w=int(get(out)[0])
                if w!=-1:
                    group,index,best=allrows[w]
                    data['best_proxy']=dict(group=group,index=index,quality=best['feasible_quality'])
                    save(Path(args.out).with_suffix('.lead.json'),
                         dict(best['best'],glass=best['glass'],quality=best['feasible_quality'],
                              source=args.out,group=group,index=index))
            data['wall_s']=time.monotonic()-st
            save(args.out,data)
            print('epoch',i,s['arm'],s['winner'],
                  [(r['quality']['proxy'],r['quality']['slack'],r['feasible_quality']['proxy']) for r in s['rows']],flush=True)

if __name__=='__main__':main()
