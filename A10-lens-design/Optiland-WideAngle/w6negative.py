"""Reverse the apodizing face and swap two real glasses. CUDA only.
The positive-stop and negative-stop families have the same solver budget.
"""
import argparse,time
from pathlib import Path
from w6gpu import cp,pulse,getstate,save,ident,get,NV
from w6guide import probe,dumpq
from w6opt import Solver
from w6search import book
G='MISC:Rubin-grey'
F='OHARA:FTL8'
PAIRS=dict(grey=(G,F),reverse=(F,G),crown=('OHARA:S-NSL2',G),iron=('MISC:Rubin-lowiron',G),
        clear=('MISC:Rubin-clear',G),bronze=('MISC:Rubin-bronze',G),dual=(G,'MISC:Rubin-bronze'),
        dense=('OHARA:BAH28',G),flint=('SCHOTT:SF6G05',G),low=('SUMITA:K-PFK90',G))
def unsigned(code):
    # Enforce the absolute cap instead of specializing it to c>=0.
    # The sign of the final surface is an outcome of optimization.
    if code.count('.999954-a[i]*h[')!=3 or code.count('bad=bad||!(a[5]>=0.);')!=1:
        raise ValueError('check physical cap')
    return code.replace('.999954-a[i]*h[','.999954-fabs(a[i])*h[').replace('bad=bad||!(a[5]>=0.);','')
class Turn(Solver):
    def __init__(self):
        super().__init__(guide=True,extra=('w6negative.cuh',),adapt=unsigned)

    def scan(self,a,doc):
        base=getstate(a.source)
        s,_=self.init([base])
        labels,cat=book()
        N=a.samples
        pool=cp.empty((N,NV))
        good=cp.zeros(N,cp.int32)
        f=cp.empty((N,10))
        cost=cp.empty(N)
        self.K('setguide',(1,),1,2)
        for key in a.groups:
            pair=cp.asarray([labels.index(x) for x in PAIRS[key]],cp.int32)
            glass=list(base['glass'])
            glass[2:4]=PAIRS[key]
            if glass[2]==glass[3]:raise ValueError('glass pair')
            for sign in a.sign:
                cnt=cp.zeros(5,cp.int32)
                for off in range(0,N,96):
                    n=min(N-off,96)
                    self.K('ncseed',(n,),1,s,cat,pair,sign,off,pool[off:],good[off:],f[off:])
                    _,c,q=self.evaluate(pool[off:off+n])
                    self.K('ncrank',((n+127)//128,),128,good,q,c,n,off,cost,cnt)
                    pulse()
                ids=cp.zeros(a.keep,cp.int32)
                out=cp.zeros((a.keep,NV));diag=cp.zeros((a.keep,11))
                self.K('ncpick',(a.keep,),128,N,pool,f,cost,out,diag,ids)
                pulse(force=True)
                key2=key+('P' if sign==1 else 'N')
                rec=dict(family=key2,sign=sign,glass=glass,counts=cnt.get().tolist(),
                         picks=ids.get().tolist(),properties=diag.get().tolist(),seeds=out.get().tolist())
                doc['screen'].append(rec)
                print('screen',key2,rec['counts'],rec['picks'],flush=True)
                save(a.out,doc)
    def optimize(self,a,doc):
        items=[]
        for rec in doc['screen']:
            if a.only and rec['family'] not in a.only:continue
            for k,j in enumerate(rec['picks']):
                if j>=0:items.append((rec['family'],j,rec['glass'],rec['seeds'][k]))
        for off in range(0,len(items),a.batch):
            start=time.monotonic()
            group=items[off:off+a.batch]
            s=cp.asarray([v[3] for v in group],cp.float64)
            q,chk=probe(self,s,0)
            row=dict(cases=[v[:3] for v in group],input=dumpq(q),guided=[])
            for mode,steps,radius,ridge in [(2,a.steps,.68,1.e-5),(1,a.steps,.54,5.e-7)]:
                self.K('setguide',(1,),1,mode)
                _,_,log=self.epoch(s,steps,radius,ridge,1.e-9)
                q,chk=probe(self,s,0)
                row['guided'].append(dict(mode=mode,quality=dumpq(q),last=log[-1].get().tolist()))
                print('restore',off,mode,[r['proxy'] for r in dumpq(q)],flush=True)
            best,bq,h=self.epoch(s,a.polish,.5,2.e-7,1.e-13)
            row.update(self.report(s,best,bq,h),wall_s=time.monotonic()-start)
            for v,g in zip(row['rows'],group):v.update(family=g[0],glass=g[2])
            print('final',off,[(v['family'],v['feasible_quality']['proxy'],v['best']['phys'][5]) for v in row['rows']],flush=True)
            win=row['winner']
            if win!=-1:
                v=row['rows'][win]
                file=Path(a.out).with_suffix('.c'+str(off)+'.json')
                if file.exists():raise FileExistsError(file)
                save(file,dict(v['best'],glass=v['glass'],quality=v['feasible_quality'],source=a.out,
                          stop_surface=5,physical_stop=True))
            doc['runs'].append(row);save(a.out,doc)
def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    start=time.monotonic()
    doc=dict(params=vars(a),device=ident(),official=False,screen=[],runs=[],
               columns='matrix_and_length_error delta tau t3 c_joint t4 stop_radius front back sample merit'.split(),
               counts='tested transfer_restored traced near_feasible allowance_half'.split())
    print('W6 pupil inversion',doc,flush=True)
    eng=Turn()
    if a.resume:doc['screen']=getstate(a.resume)['screen']
    else:eng.scan(a,doc)
    doc['scan_time']=time.monotonic()-start
    save(a.out,doc)
    if not a.scan:eng.optimize(a,doc)
    doc['wall_s']=time.monotonic()-start
    save(a.out,doc)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True)
    p.add_argument('--source',default='KWp3')
    p.add_argument('--groups',nargs='+',choices=tuple(PAIRS),default=['grey','reverse','crown','bronze'])
    p.add_argument('--sign',nargs='+',type=int,choices=[-1,1],default=[1,-1])
    p.add_argument('--samples',type=int,default=600)
    p.add_argument('--keep',type=int,default=3)
    p.add_argument('--steps',type=int,default=14)
    p.add_argument('--polish',type=int,default=32)
    p.add_argument('--batch',type=int,default=6)
    p.add_argument('--only',nargs='+')
    p.add_argument('--resume')
    p.add_argument('--scan',action='store_true')
    a=p.parse_args()
    if not (0<a.samples<=65536 and 1<=a.keep<=a.samples and 0<a.batch<=16):raise ValueError()
    main(a)
