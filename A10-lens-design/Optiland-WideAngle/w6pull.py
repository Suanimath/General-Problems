"""Direct discrete MTF derivative through true stop aiming, spherical
refraction, optical path, absorption and the paraxial chart. CUDA FP64 only.
"""
from pathlib import Path
import time,argparse
from w6gpu import cp,pulse,get,save,ident,getstate,NV,NZ
from w6pixel import Pixel
from w6opt import Solver
from w6blank import controls,adapt
WPN=NZ+48
WPGR=89
class Pull(Pixel):
    def __init__(self,mode='fine',order=(7,9,6,8),rim=16):
        self.mode=mode
        change=(lambda src:adapt(src,controls(mode))) if mode!='original' else None
        Solver.__init__(self,order,rim,extra=('w6pixel.cuh','../o6disp.cuh','w6pull.cuh'),adapt=change)
    def image(self,s,n,inv,need):
        refs,_=self.sampled(s)
        E=cp.empty((12,n*n//2,2))
        rows=cp.empty((12,n,10))
        T=cp.empty((12,10))
        adj=cp.empty((12,14))
        obj=cp.empty(9)
        self.K('pupil6',(n*n//256,12),128,s,refs,n,E,inv)
        self.K('autocorr6',(n,12),n,refs,n,E,rows,inv)
        self.K('sum6',(12,),n,rows,n,T)
        self.K('back6',(1,),1,T,refs,n,adj,obj,inv)
        pix=None
        if need:
            pix=cp.empty_like(E)
            self.K('pixel6',(n*n//256,12),128,adj,n,refs,E,pix)
        pulse()
        return obj,refs,pix,adj
    def reverse(self,s,n,refs,pix,adj,inv,component=0):
        acc=cp.zeros((12,WPGR))
        if component!=3:
            tmp=cp.empty((12,n*n//64,WPGR))
            limit=256
            for k in range(0,n*n//256,limit):
                self.K('wpSamples',(min(n*n//256-k,limit),12),128,s,refs,n,k*128,pix,component,tmp,inv)
                pulse()
            self.K('wpAccumulate',(WPGR,12),128,n,tmp,acc)
        self.K('wpCardinal',(12,),32,s,refs,adj,component,acc,inv)
        per=cp.empty((12,WPN));total=cp.empty(WPN)
        self.K('wpChart',(WPN,),32,s,acc,per,total)
        pulse()
        return total,per,acc
    def test(self,s,n,grad,keys,eps):
        res=[]
        for key in keys:
            inv=cp.zeros(1,cp.int32);steps=cp.empty(WPN)
            buf=cp.empty_like(s);scores=cp.empty((2,9));line=cp.empty(6)
            for side in range(2):
                self.K('wpMove',(1,),1,s,key,eps,buf,steps,side)
                a=self.image(buf,n,inv,False)
                scores[side]=a[0]
            self.K('wpTest',(1,),128,steps,grad,scores,line)
            pulse()
            out=dict(key=key,invalid=inv.get().tolist(),data=get(line))
            print('difference',n,key,out['data'],flush=True)
            res.append(out)
        return res
def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    doc=dict(params=vars(a),device=ident(),official=False,results=[],chart='29 geometry, 24 refractive index FdC, 24 bulk power FdC',
         columns='plus, minus, centered half-change, exact first variation, absolute difference, relative difference',
         parts='total, log amplitude, wavefront incl. reference, registration and lag')
    start=time.monotonic()
    e=Pull(a.profile)
    for key in a.source:
        src=getstate(key);S,_=e.init([src])
        for n in a.grid:
            clock=time.monotonic()
            inv=cp.zeros(4,cp.int32)
            score,refs,px,adj=e.image(S,n,inv,True)
            row=dict(key=key,glass=src['glass'],n=n,score=get(score),waves=[],time_image=time.monotonic()-clock)
            allv=cp.empty((4,WPN))
            for m in range(4 if a.split else 1):
                t=time.monotonic()
                v,per,acc=e.reverse(S,n,refs,px,adj,inv[m:m+1],m)
                if inv[m].item() or not cp.all(cp.isfinite(v)).item():raise ValueError(('invalid',m,inv.get().tolist()))
                allv[m]=v
                w=dict(gradient=get(v),by_field=per.get().tolist(),raw=acc.get().tolist(),seconds=time.monotonic()-t)
                row['waves'].append(w)
                print('reverse',key,n,m,row['score'][0],w['seconds'],w['gradient'][:3],flush=True)
            if a.split:
                err=cp.empty(WPN)
                e.K('wpCombine',(1,),128,allv[0],allv[1:],err)
                row['closure']=get(cp.max(err).reshape(1))[0]
                print('closure',row['closure'],flush=True)
            row.update(invalid=inv.get().tolist())
            doc['results'].append(row)
            save(a.out,doc)
            row['verification']=e.test(S,n,allv[0],a.check,a.eps)
            doc['seconds']=time.monotonic()-start
            save(a.out,doc)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',nargs='+',default=['runs/w6blank1.best.json'])
    p.add_argument('--profile',choices=('wide','trim','fine','original'),default='fine')
    p.add_argument('--grid',nargs='+',type=int,choices=(128,256,512),default=[256])
    p.add_argument('--split',action='store_true')
    p.add_argument('--check',nargs='*',type=int,default=[0,5,21,28,29,39,48,51,59,72,-1])
    p.add_argument('--eps',type=float,default=1.e-6)
    p.add_argument('--out',required=True)
    main(p.parse_args())

