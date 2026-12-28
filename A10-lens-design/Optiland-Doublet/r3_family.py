"""Isolate potentially feasible material/thickness components by outward
Bernstein evaluation. Geometric necessary conditions only, no ray scoring.
"""
import numpy as np,cupy as cp
from pathlib import Path
from duty import pace
import time,json,sys


def compile_family(extra=''):
    src=Path('r3_box.cu').read_text().split('struct Camera')[0]
    src+=Path('r3_family.cu').read_text()+extra
    return cp.RawModule(code=src,options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))


class Chart:
    def __init__(self,key,extra='',stride=1):
        tab=dict(np.load('runs/r3_'+key+'_inputs.npz'))
        self.tab=tab
        self.mod=compile_family(extra)
        self.index=cp.asarray(tab['table'])
        self.ab=cp.asarray(tab['ab'])
        self.f=cp.asarray(tab['f'])
        self.minx=float(tab['minx'])
        n=len(self.index)
        if stride:
            i=cp.arange(0,n*n,stride,dtype=cp.int32)
            pairs=cp.column_stack((i//n,i%n))[i//n!=i%n]
            if stride!=1:pairs=cp.vstack((cp.asarray(tab['ref'][None,:]),pairs))
            self.setup(pairs)
    def setup(self,pairs):
        n=len(pairs)
        self.pairs=cp.ascontiguousarray(pairs,dtype=cp.int32)
        self.coef=cp.empty((n,19,2))
        self.status=cp.full(n,-1,dtype=cp.int32)
        k=self.mod.get_function('material')
        raw=cp.asarray(self.tab['raw']);basis=cp.asarray(self.tab['basis'])
        for j in range(0,n,196608):
            z=min(n-j,196608)
            k(((z+127)//128,),(128,),(raw,basis,self.pairs[j:],np.int32(z),self.coef[j:],self.status[j:]))
            pace(cp)
        assert int(cp.min(self.status))>=0
    def apply(self,ix,x,geom=False,front=True):
        k=self.mod.get_function('screen')
        n=len(ix);flags=cp.empty(n,dtype=cp.int32)
        if geom:q=cp.full((n,7,2),cp.nan)
        assert ix.flags.c_contiguous and ix.dtype==cp.int32 and x.flags.c_contiguous and x.dtype==cp.float64
        for j in range(0,n,262144):
            z=min(n-j,262144)
            k(((z+127)//128,),(128,),(self.coef,self.pairs,self.ab,self.index,self.f,ix[j:],x[j:],
               np.int32(z),np.int32(front),flags[j:],q[j:] if geom else np.uint64(0)))
            pace(cp)
        return (flags,q) if geom else flags
    def check(self,key):
        idx=cp.where((self.pairs==cp.asarray(self.tab['ref'])).all(axis=1))[0][:1].astype(cp.int32)
        assert len(idx)==1 and int(self.status[idx][0])==0
        actual=self.coef[idx][0].get();ref=self.tab['coef']
        assert (actual[:,0]<=ref[:,0]).all() and (actual[:,1]>=ref[:,1]).all()
        x=cp.asarray(self.tab['ref_x'][None])
        code,ray=self.apply(idx,x,True)
        width=(actual[:,1]-actual[:,0])/np.maximum(abs(ref[:,0]),1.e-22)
        print('reference',idx.get(),int(code[0]),'max relative width',max(width))
        if key=='actual':
            r=ray[0].get()
            expect=self.tab['reference']*np.array([1./self.tab['f'].mean()]*4+[self.tab['f'].mean()]*3)
            assert (r[:,0]<=expect).all() and (r[:,1]>=expect).all()
            print('geometry half width',np.round((r[:,1]-r[:,0])*.5,12))


def split(i,x):
    j=cp.concatenate((i,i))
    m=.5*(x[:,0]+x[:,1])
    y=cp.vstack((cp.column_stack((x[:,0],m)),cp.column_stack((m,x[:,1]))))
    return j,y


def test(key='actual',stride=233,depth=14):
    t0=time.monotonic()
    print('gpu',cp.cuda.runtime.getDeviceProperties(0)['name'])
    model=Chart(key,stride=stride)
    model.check(key)
    masked=int((model.status!=0).sum())
    ix=cp.where(model.status==0)[0].astype(cp.int32)
    x=cp.tile(cp.array([model.minx,1.]),(len(ix),1))
    print('start',len(ix),'singular',masked)
    rows=[]
    for j in range(depth+1):
        original=len(ix)
        codes=model.apply(ix,x)
        hit=codes==0
        ix=ix[hit];x=x[hit]
        size=int(cp.unique(ix).size)if len(ix)else 0
        hist=cp.bincount(codes,minlength=10).get().tolist()
        rows.append([j,original,len(ix),size,hist])
        print('level',j,len(ix),size,hist,'seconds',round(time.monotonic()-t0,1))
        if not size or j>=depth or len(ix)>4000000:break
        ix,x=split(ix,x)
    doc=dict(target=key,stride=stride,depth=depth,unknown=masked,log=rows,time=time.monotonic()-t0)
    path='runs/r3'+key+('_full' if stride==1 else '_pilot')
    Path(path+'.json').write_text(json.dumps(doc,indent=2)+'\n')
    if len(ix):
        np.savez_compressed(path+'.npz',unresolved=model.pairs[model.status!=0].get(),
            ids=ix.get(),pairs=model.pairs[ix].get(),boxes=x.get())


if __name__=='__main__':test(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
