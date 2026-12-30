"""Exchange constraints by a GPU dual lower envelope on catalogue pairs.
One reference and one set of fixed triples per small call. No CPU numerics.
"""
from pathlib import Path
import argparse
import time
from w6gpu import (cp,get,save,getstate,ident,pulse,unpack,NV,NC,NZ,NY,QKEYS)
from w6opt import Solver,NS,NUMD
from w6search import Search,triples,book,MS,SLOTS,ARMS

NREC=19
COLS=('E2 E6 lower_before unconstrained predicted lower_at_pair pair_gap primal '
      'complementarity stationarity active passes largest_step dual_norm ridge '
      'validated_proxy anchor triple slot').split()

class Exchange(Search):
    def __init__(self):
        Solver.__init__(self,extra=('w6glass.cuh','w6dual.cuh'),guide=True)

    def one(self,key,args,output):
        v,keytable=book()
        g=len(v)
        states,_=self.init([getstate(key)])
        self.K('setguide',(1,),1,0)
        model=self.response(states,args.ridge,args.price,0,retain=True)
        Q,X,C0,dual,info,fail=model
        H,G,B,cross,directions=self.unreduced
        ts=triples(args.profile)
        tr=cp.asarray([[v.index(k) for k in triple] for triple in ts],dtype=cp.int32)
        groups=len(ts)
        ok=cp.empty(g,cp.int32)
        self.K('usable',((g+127)//128,),128,keytable,g,ok,int(args.extended))
        filters=cp.empty((1,3),cp.int32)
        self.K('filters',(1,3),1,states,keytable,g,filters)
        counts=cp.empty(2)
        self.K('census',(1,),256,ok,g,fail,1,counts)
        valid,errors=get(counts)
        if errors:raise RuntimeError('Bad derivative columns '+str(fail.get().tolist()))
        terms=cp.empty((groups,MS+1))
        self.K('fixed3',(groups,1),1,keytable,tr,states,Q,terms)
        edges=cp.empty((groups,2*g,13))
        self.K('edges',((2*g+127)//128,groups,1),128,keytable,ok,g,states,Q,terms,edges)
        pulse()
        keep=args.keep
        stride=keep*args.rounds
        top=cp.empty((groups,g,4,2))
        picks=cp.empty((groups,keep,2))
        mult=groups*keep
        cuts=cp.empty((groups,stride,MS))
        table=cp.empty((groups,stride,2,g))
        LH=cp.empty((mult,NZ+1,NZ))
        LG=cp.empty((mult,NC,NZ))
        LC=cp.empty((mult,NS,NC))
        lm=cp.empty(mult)
        delta=cp.empty((mult,MS))
        bad=cp.empty(mult,cp.int32)
        steps=cp.empty((mult,NUMD,NZ+NC+8))
        rows=cp.empty((groups,stride,NREC))
        dest=cp.empty((groups,stride,NV))
        for r in range(args.rounds):
            cursor=r*keep
            self.K('lowerpick',(g,groups),128,terms,edges,table,g,stride,cursor,int(not args.keep_base),top)
            self.K('kmin',(groups,),256,top,g*4,keep,picks)
            self.K('instantiate',(mult,),128,picks,keep,groups,terms,edges,g,H,G,B,cross,directions,
                   LH,LG,LC,lm,delta,bad)
            self.K('solve',(mult,NUMD),128,LH,LG,LC,bad,lm,steps)
            self.K('makecut',(mult,),128,picks,H,G,C0,Q,X,delta,steps,keep,groups,stride,cursor,cuts,rows)
            self.K('cuttable',((g+127)//128,groups,keep),128,cuts,terms,edges,g,stride,cursor,table)
            self.K('recover',(mult,),1,keytable,tr,states,steps,picks,keep,groups,stride,cursor,dest)
            pulse()
        ids=cp.empty(groups,cp.int32)
        stats=cp.empty((groups,4))
        self.K('choose_dual',(groups,),1,rows,stride,keep,ids,stats)
        pulse(force=True)
        indices=ids.get().tolist()
        diag=dict(source=key,catalog_eligible=valid,triples=ts,
                  history_keys=COLS,history=rows.get().tolist(),selection=indices,
                  stats_keys=['last_lower','best_validated_proxy','gap','validated_with_repetitions'],
                  stats=stats.get().tolist())
        output['diagnostics'].append(diag)
        hits=filters.get().tolist()[0]
        for j,t in enumerate(indices):
            print('dual',key,ts[j],diag['stats'][j],t,flush=True)
            if t<0:continue
            winner=dict(zip(COLS,diag['history'][j][t]))
            glass=[None]*8
            for pos,gid in zip((0,2,7),hits):
                if gid>=0:glass[pos]=v[gid]
            for pos,material in zip(SLOTS,(v[int(winner['E2'])],*ts[j][:2],
                                              v[int(winner['E6'])],ts[j][2])):
                glass[pos]=material
            if None in glass:continue
            output['proposals'].append(dict(anchor=key,glass=glass,prediction=winner,
                                      schur=unpack(get(dest[j,t]))))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',nargs='+',default=['KWp3','zP1'])
    p.add_argument('--profile',choices=['small','reference','front','extended'],default='front')
    p.add_argument('--extended',action='store_true')
    p.add_argument('--keep-base',action='store_true')
    p.add_argument('--keep',type=int,default=2)
    p.add_argument('--rounds',type=int,default=8)
    p.add_argument('--ridge',type=float,default=3.e-7)
    p.add_argument('--price',type=float,default=2.e-7)
    p.add_argument('--out',required=True)
    args=p.parse_args()
    if Path(args.out).exists():raise FileExistsError(args.out)
    if args.rounds<1 or args.rounds>32 or args.keep<1 or args.keep>4:raise ValueError('batch not supported')
    start=time.monotonic()
    out=dict(options=vars(args),device=ident(),official=False,diagnostics=[],proposals=[])
    print('W6 exchange',out,flush=True)
    engine=Exchange()
    out['calibration']=engine.calibrate()
    for key in args.source:
        engine.one(key,args,out)
        out['wall_s']=time.monotonic()-start
        save(args.out,out)
        cp.get_default_memory_pool().free_all_blocks()
if __name__=='__main__':main()
