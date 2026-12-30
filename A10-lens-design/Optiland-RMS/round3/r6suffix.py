"""Restricted continuous completion on any set of six real optical glasses.
Loaded by r6tree.py when --method ... requests a comparison.
"""
from pathlib import Path
from o6host import cp,pulse
from r6gpu_search import down
from o6pair import Graph

class Suffix:
    def __init__(self,K,dims,mask,lo,hi,pitch,order,d,Q):
        self.K=K
        self.dims=dims
        self.p=pitch
        self.limits=(lo,hi,mask)
        self.counts=down(dims)
        self.hook=cp.RawModule(code=Path('../../o6pair.cuh').read_text(),
                  options=('--std=c++17','--prec-div=true','--prec-sqrt=true','--fmad=false'))
        self.u=cp.empty_like(d)
        B=cp.empty((19,19));Q0=cp.empty_like(B)
        self.Q=cp.empty((64,19,19));stats=cp.empty((64,3));err=cp.zeros(1,cp.int32)
        K('suffixCoords',(4,),128,pitch,order,dims,d,Q,self.u,B,Q0)
        K('suffixMatrices',(64,),128,B,Q0,self.Q,stats,err)
        pulse()
        if err.item() or not cp.all(cp.isfinite(self.Q)).item():raise ArithmeticError('unstable suffix')
        self.pivots=down(stats[-1])
        self.minrelax=stats[-1,2]
        self.mats=stats
        self.look=False
        self.tested=[]
    call=Graph.call
    def real_slot(self,path,depth,dim,rows,scores):
        if depth==5:return
        n=len(path)*dim;queries=n*(5-depth)
        check=cp.empty((queries,2))
        self.K('rlookChoice',((queries+3)//4,),128,self.p,depth,dim,len(path),
               self.dims,self.u,self.Q,path,scores,check)
        self.K('rlookCombine',((n+127)//128,),128,depth,dim,len(path),*self.limits,
               path,check,rows,scores)
        self.tested.append(queries)
        pulse()
    def audit(self,truth):
        K=self.K
        cert=[]
        for depth,dim in enumerate(self.counts[:-1]):
            num=int(cp.prod(self.dims[:depth],dtype=cp.int64).item()) if depth else 1
            n=num*dim
            path=cp.zeros((num,6),cp.int32)
            K('rlookParents',((num+127)//128,),128,num,depth,self.dims,path)
            scores=cp.empty(n);rows=cp.empty((n,2));diff=cp.empty_like(truth)
            K('suffixScore',((n+127)//128,),128,self.p,depth,dim,*self.limits,-1,
                num,self.dims,self.u,self.Q,path,rows,scores)
            self.real_slot(path,depth,dim,rows,scores)
            K('rlookAudit',((len(truth)+127)//128,),128,num,dim,len(truth),truth,scores,diff)
            cert.append(cp.max(diff))
            pulse()
        diag=cp.stack(cert)
        if not cp.all(cp.isfinite(diag)&(diag<1.e-7)&(diag>-1.e35)).item():
            raise ArithmeticError(('real-slot completion',down(diag)))
        return down(diag)
    def merge(self,rows,take):
        while True:
            blocks=(len(rows)+511)//512
            small=cp.empty((blocks*take,2))
            self.call('merge',(blocks,),256,rows,len(rows),take,small)
            rows=small
            if blocks==1:return rows
    def expand(self,width,subset):
        K=self.K;take=width+1;bounds=[]
        path=cp.zeros((1,6),cp.int32)
        for depth,dim in enumerate(self.counts):
            n=len(path)*dim
            scores=cp.empty(n);rows=cp.empty((n,2))
            K('suffixScore',((n+127)//128,),128,self.p,depth,dim,*self.limits,subset,
                len(path),self.dims,self.u,self.Q,path,rows,scores)
            if self.look:self.real_slot(path,depth,dim,rows,scores)
            rows=self.merge(rows,take)
            dest=cp.zeros((width,6),cp.int32);best=cp.empty(width)
            valid=cp.zeros(1,cp.int32);stats=cp.empty(2)
            self.call('gather',(1,),take,6,depth,self.dims,rows,width,path,scores,dest,best,valid,stats)
            pulse()
            count=valid.item()
            if not count:raise ValueError(('no prefix',subset,depth,dim))
            path=dest[:count];best=best[:count];bounds.append(stats)
        return path,best,cp.stack(bounds)
    def search(self,width,stratify,look=False):
        if not 1<=width<=255:raise ValueError('width')
        if stratify and look:raise ValueError('mask already fixed')
        self.look=look
        masks=[-1]
        if stratify:
            work=cp.empty(64,cp.int32);num=cp.zeros(1,cp.int32)
            self.K('suffixMask',(1,),1,self.dims,*self.limits,work,num)
            masks=down(work[:num.item()])
            if not masks:raise ValueError('empty mask list')
        store=[]
        for subset in masks:store.append(self.expand(width,subset))
        paths=cp.concatenate([t[0] for t in store])
        values=cp.concatenate([t[1] for t in store])
        cuts=cp.stack([t[2] for t in store])
        if stratify:
            n=len(values)
            tmp=cp.empty((n,2))
            self.K('suffixMerge',((n+127)//128,),128,values,n,tmp)
            ranked=self.merge(tmp,width+1)
            k=min(n,width)
            new=cp.empty((k,6),cp.int32);best=cp.empty(k)
            self.K('suffixPaths',(1,),k,ranked,paths,new,best)
            cap=ranked[width,0]
        else:new,best,cap=paths,values,cp.full((),1.e45)
        omitted=cp.minimum(cp.min(cuts[:,:,1]),cap)
        lower=cp.minimum(best[0],omitted)
        if not cp.all(cp.isfinite(best)&(best<1.e35)).item():raise ArithmeticError('invalid suffix')
        cert=cp.sum(best+1.e-7<omitted)
        rec=dict(masks=masks,pivots=self.pivots,cut_first_last=down(cuts),
            excluded=omitted.item(),lower=lower.item(),best=best[0].item(),
            gap=(best[0]-lower).item(),before_next=cert.item())
        pulse()
        if look:rec.update(warp_queries_by_level=self.tested.copy())
        return new,best,rec,dict(dual=[self.minrelax.item()])

