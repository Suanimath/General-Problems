"""Joint glass selection by additively reparameterized pairwise energies.
Input costs/IDs, conditional minima, ordering and error bounds live on CUDA.
Host-side integers are only allocation/launch lengths and control signals.
"""
from pathlib import Path
from o6host import cp,pulse

def tolist(v):return v.get().tolist()

class Graph:
    def __init__(self,dims,must=0):
        self.must=must
        self.n=dims
        self.m=m=len(dims)
        if m<2 or m>8 or dims.dtype!=cp.int32 or (dims<=0).any().item():raise ValueError('dimensions')
        self.D=D=cp.max(dims).item()
        self.u=cp.full((m,D),1.e45,cp.float64)
        self.h=cp.zeros((m,m,D))
        lens=cp.where(cp.eye(m,dtype=cp.bool_),0,dims[:,None]*dims[None,:]).astype(cp.int32)
        end=cp.cumsum(lens.reshape(-1),dtype=cp.int32)
        self.off=(end-lens.reshape(-1)).copy()
        self.edges=cp.empty(end[-1].item())
        self.hook=cp.RawModule(code=Path(__file__).with_suffix('.cuh').read_text(),
            options=('--std=c++17','--prec-div=true','--prec-sqrt=true','--fmad=false'))
        self.trail=cp.empty((m,m,D,2))
        self.floor=cp.empty((m,m,4))
        self.args=(m,D,self.n,self.off,self.edges)
        self.one=cp.empty((m,D))
    def call(self,name,grid,th,*args):
        packed=tuple(cp.int32(x) if type(x) is int else x for x in args)
        self.hook.get_function('o6'+name)(grid,(th,),packed)
    def lower(self,low,high):
        m,D=self.m,self.D
        self.call('rowfloor',(D,m*m),128,*self.args,self.h,self.trail)
        self.call('floor',(m*m,),128,m,D,self.n,self.trail,self.u,self.floor)
        out=cp.empty(1)
        self.call('dual',(1,),256,m,low,high,self.must,self.floor,out)
        pulse()
        return out
    def diffuse(self,steps,low,high):
        m,D=self.m,self.D
        old=self.u.copy()
        bounds=[self.lower(low,high)]
        for s in range(steps):
            for i in (range(m) if not s%2 else reversed(range(m))):
                self.call('star',(D,m),128,*self.args,self.h,i,self.one)
                self.call('average',((D+127)//128,),128,m,D,self.n,i,self.one,self.u,self.h)
            bounds.append(self.lower(low,high))
        diff=cp.abs(old-self.u-cp.sum(self.h,axis=1))
        # The unrestricted dual is monotone. A separate cardinality-specific
        # minimum need not be monotone under unrestricted local updates.
        delta=cp.max(cp.where(cp.arange(D)[None,:]<self.n[:,None],diff,0.))
        if not (delta<1.e-9).item():raise ArithmeticError(('reparameterization',delta.item()))
        return dict(dual=tolist(cp.concatenate(bounds)),additive_error=delta.item())
    def search(self,low,high,width):
        if not 0<=low<=high<=self.m or not 1<=width<=255:raise ValueError('controls')
        m,D=self.m,self.D
        path=cp.zeros((1,m),cp.int32)
        prefix=cp.zeros(1)
        levels=[];drop=[]
        for depth,dim in enumerate(tolist(self.n)):
            b=len(path);cnt=b*dim
            ctx=cp.empty((b,m,D));env=cp.empty((b,m,D,2));exact=cp.empty(cnt)
            rows=cp.empty((cnt,2))
            self.call('context',((D+127)//128,m-depth,b),128,*self.args,self.h,self.u,depth,path,ctx)
            if depth+1<m:
                # Limit grid duration by tiling the already retained prefixes.
                for off in range(0,b,24):
                    z=ctx[off:off+24]
                    self.call('envelope',(dim,m-depth-1,len(z)),128,*self.args,self.h,depth,z,env[off:])
                    pulse()
            self.call('bound',((dim+63)//64,b),64,m,D,self.n,depth,low,high,self.must,prefix,path,ctx,env,self.floor,rows,exact)
            take=width+1
            while True:
                nb=(len(rows)+511)//512
                small=cp.empty((nb*take,2))
                self.call('merge',(nb,),256,rows,len(rows),take,small)
                rows=small
                if nb==1:break
            new=cp.zeros((width,m),cp.int32);values=cp.empty(width)
            valid=cp.zeros(1,cp.int32);stats=cp.empty(2)
            self.call('gather',(1,),take,m,depth,self.n,rows,width,path,exact,new,values,valid,stats)
            pulse()
            kept=valid.item()
            if not kept:raise ValueError(('No valid prefix',depth,dim))
            prefix=values[:kept];path=new[:kept]
            levels.append(dict(generated=cnt,kept=kept,minimum_and_first_omitted=tolist(stats)))
            drop.append(stats[1:])
        omitted=cp.min(cp.concatenate(drop))
        lower=cp.minimum(omitted,prefix[0])
        return path,prefix,dict(levels=levels,best=prefix[0].item(),excluded_lower=omitted.item(),
                 lower=lower.item(),gap=(prefix[0]-lower).item(),before_next=cp.sum(prefix<omitted).item())

