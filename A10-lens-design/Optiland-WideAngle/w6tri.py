"""CUDA exact top-K on a three-position frozen-contact quadratic, with full QP re-evaluation.
All optical work, reductions and ranking are on the GPU.
"""
import argparse,time,itertools
from pathlib import Path
from w6gpu import (get,save,getstate,ident,pulse,unpack,cp,NV,NC,NZ,NY)
from w6opt import Solver,NS,NUMD
from w6search import Search,book,MS,SLOTS
from w6dual import NREC,COLS
BCOLS='last_parent last_material fixed_score'.split()+COLS[3:]
class Tri(Search):
    def __init__(self,cross=False):
        extra=('w6glass.cuh','w6dual.cuh','w6beam.cuh','w6tri.cuh')
        Solver.__init__(self,extra=extra+(('w6cross.cuh',) if cross else ()),guide=True)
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
        print('W6 triangle',key,valid,qkey,flush=True)
        D=cp.empty((5,n,6))
        self.K('deltaBook',((n+127)//128,5),128,s,cat,n,1.,D)
        t0=time.monotonic()
        lockbase=getstate(key)['glass']
        spec=[SLOTS.index(j) for j in a.trio]
        codes=[-1 if j in a.trio or a.cross else names.index(lockbase[j]) for j in SLOTS]
        order=cp.asarray(spec,cp.int32)
        lock=cp.asarray(codes,cp.int32)
        count=a.width
        refq=cp.empty(1);solo=cp.empty((3,n));valid3=cp.empty((3,n),cp.int32);meta=cp.empty(6)
        first=active
        details={}
        if a.cross:
            hidden=cp.asarray([i for i in range(5) if i not in spec],cp.int32)
            if a.profile>=0:
                first=cp.empty_like(active)
                profile=cp.zeros(4)
                self.K('pcProfile',(1,),1,active,hidden,a.profile,first,profile)
                details['profile']=get(profile)
                if profile[0].item()<=0:raise ValueError('singular pair profile')
        self.K('triData',((3*n+127)//128,),128,first,order,lock,D,n,ok,int(a.outside),refq,solo,valid3,meta)
        print('metric base and cardinality',get(meta),flush=True)
        E=cp.empty((3,n,n))
        self.K('triTable',((n*n+127)//128,3),128,first,order,D,n,refq,solo,valid3,E)
        pair=cp.empty((n*n,2))
        for i in range(0,n,a.slice):
            self.K('triMin',((n+15)//16,(min(a.slice,n-i)+15)//16),256,E,n,i,pair)
            pulse()
        def reduce(p):
            while len(p)>count:
                b=(len(p)+511)//512
                dest=cp.empty((b*count,2))
                self.K('triMerge',(b,),256,p,len(p),count,dest)
                p=dest
                pulse()
            return p
        sub=reduce(pair)
        del pair
        cand=cp.empty((n*count,2))
        self.K('triFull',((n+127)//128,count),128,sub,E,n,cand)
        selected=reduce(cand)
        ids=cp.empty((count,5),cp.int32);cost=cp.empty(count)
        self.K('triLabels',(count,),1,order,lock,selected,n,ids,cost)
        pulse(force=True)
        if a.cross:
            details.update(first_three=ids.get().tolist(),first_cost=get(cost),complement=hidden.get().tolist())
            parents=ids
            bias=cp.empty((count,13))
            self.K('pcBase',(count,),32,active,hidden,D,n,parents,bias)
            self.K('pcEdge',((n*n+127)//128,3),128,active,hidden,D,n,ok,int(a.outside),count,bias,E)
            pulse()
            pair=cp.empty((count*n,2))
            for i in range(0,count,a.slice):
                self.K('triMin',((n+15)//16,min(a.slice,count-i)//16),256,E,n,i,pair)
                pulse()
            sub=reduce(pair)
            del pair
            self.K('triFull',((n+127)//128,count),128,sub,E,n,cand)
            selected=reduce(cand)
            ids=cp.empty_like(parents)
            parent_indices=cp.empty(count,cp.int32)
            self.K('pcIds',(count,),32,selected,hidden,parents,n,ids,cost,parent_indices)
            pulse(force=True)
            details['parent_indices']=parent_indices.get().tolist()
            print('cross',key,details.get('profile'),details['first_cost'][0],get(cost[:3]),flush=True)
        del E,cand
        dt=time.monotonic()-t0
        print('triangle head',key,get(cost[:5]),dt,flush=True)
        if cp.any(cost>=1.e30).item() or cp.any(cost[1:]<cost[:-1]).item():raise ValueError('K-best output')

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
        rec=dict(anchor=key,group=tuple(a.trio),eligible=valid,active_info=qkey,exact_cost=get(cost),armspec=a.trio,contraction_s=dt,meta=get(meta),
           qp_passes_and_max_metric_error=get(stats),winner_indices=idx,locks=lockbase,
           prefix_fields=BCOLS,geometry_budget=count,proposed_ids=ids.get().tolist(),
           warm_start_quality=[dict(zip(BCOLS,get(rows[j]))) for j in idx if j>=0])
        if a.cross:rec['cross']=details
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
            doc['proposals'].append(dict(anchor=key,arm="triple" if not a.all else "".join(map(str,a.trio)),glass=glass,prediction=prediction,
                                      schur=unpack(get(out[j]))))
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',nargs='+',default=['Ch8','KWp3','zP1'])
    p.add_argument('--width',type=int,default=128)
    p.add_argument('--keep',type=int,default=8)
    p.add_argument('--ridge',type=float,default=3.e-7)
    p.add_argument('--price',type=float,default=2.e-7)
    p.add_argument('--active',type=int,choices=(0,1,2),default=1)
    p.add_argument('--extended',action='store_true')
    p.add_argument('--no-diversity',action='store_true')
    p.add_argument('--out',required=True)
    p.add_argument("--trio",type=int,nargs=3,choices=SLOTS,default=[1,3,5])
    p.add_argument("--outside",action="store_true")
    p.add_argument('--cross',action='store_true',help='Open all pairs for the two remaining physical slots')
    p.add_argument('--profile',type=float,default=-1.,help='Regularize conditional continuous pair, negative keeps reference pair')
    p.add_argument("--slice",type=int,default=16)
    p.add_argument("--all",action="store_true",help="All ten choices of three free slots from a realized system")
    a=p.parse_args()
    if a.cross and a.width%16:raise ValueError('Cross width must be a multiple of 16')
    if Path(a.out).exists():raise FileExistsError(a.out)
    if not (1<=a.width<=256 and len(set(a.trio))==3 and a.slice>=16 and a.slice%16==0 and 1<=a.keep<=32):raise ValueError()
    t0=time.monotonic()
    doc=dict(options=vars(a).copy(),device=ident(),official=False,diagnostics=[],proposals=[])
    print('W6 triangle',doc,flush=True)
    eng=Tri(a.cross)
    for key in a.source:
        for trio in (itertools.combinations(SLOTS,3) if a.all else (a.trio,)):
            a.trio=trio
            eng.run(key,a,doc)
        doc['wall_s']=time.monotonic()-t0
        save(a.out,doc)
if __name__=='__main__':main()
