"""Continuous response classes for all front tangent doublets, second
stage. First use a 3-degree rim ray and any subset of axial pupil rings.
"""
from r3_family import Chart,cp,np,json,Path,pace,time,sys,split
from r3_glass import pupil
from r2_path import box,Interval
from r3_stationary import report


def basics():
    raw=Path('r3_focal.cu').read_text()
    q=raw[:raw.index('struct FinalCap')]
    return q[:q.index('DX I par()')]+'''DX I par(){return I(-1.,1.);}
'''+q[q.index('DX I full('):]+Path('r3_tube.cu').read_text()+'\n'


class Stage:
    def __init__(self,key,prev,extra='',pilot=1):
        self.key=key
        pre=np.load('runs/r3'+key+prev+'.npz')
        if 'unresolved' in pre:assert len(pre['unresolved'])==0
        model=Chart(key,basics()+extra,stride=0)
        src_pairs=pre['pairs'][::pilot];bb=pre['boxes'][::pilot]
        pairs,ix=np.unique(src_pairs,axis=0,return_inverse=True)
        model.setup(cp.asarray(pairs))
        assert int((model.status!=0).sum())==0
        self.mod=model
        self.idx=cp.asarray(ix.ravel(),dtype=cp.int32)
        self.x=cp.ascontiguousarray(cp.asarray(bb))
        self.pairs=pairs
        self.threshold=.00430065
        nodes,rad,angles=pupil()
        assert np.array_equal(nodes,model.tab['nodes'])
        assert np.array_equal(angles,model.tab['angles'])
        rim=np.load('runs/r3_pupil.npz')['rim'][[64,192]]
        base=report('r3focus')['prescription']['surfaces'][-1]['thickness_after_mm']
        self.rad,self.rim,self.angles,self.base,self.nodes=map(cp.asarray,(rad,rim,angles,[base,base],nodes))
        self.refmask=cp.all(model.pairs==cp.asarray(model.tab['ref']),axis=1)
        if key=='actual' and bool(self.refmask.any()):model.check(key)
        if key=='actual'and pilot==1:
            assert bool(self.refmask.any())
            self.live_check(self.idx,self.x)
    def live_check(self,i,x):
        m=self.mod
        if self.key=='actual' and bool(self.refmask.any()):
            a,b=m.tab['ref_x']
            assert bool(cp.any(self.refmask[i]&(x[:,0]<=a)&(x[:,1]>=b)))
    def axial(self,i,x):
        m=self.mod
        fun=m.mod.get_function('axialcheck')
        flags=cp.full(len(i),-1,dtype=cp.int32)
        assert i.flags.c_contiguous and x.flags.c_contiguous
        for j in range(0,len(i),24576):
            n=min(len(i)-j,24576)
            fun(((n+63)//64,),(64,),(m.coef,m.pairs,m.ab,m.index,m.f,i[j:],x[j:],np.int32(n),
               self.rad,self.rim,self.angles,self.base,np.float64(self.threshold),flags[j:]))
            pace(cp)
        assert int(cp.min(flags))>=0
        return flags
    def save(self,path,i,x,iters,t0):
        data=dict(materials=len(self.pairs),input=len(self.x),
          retained=len(x),remaining_pairs=int(cp.unique(i).size),threshold=self.threshold,
          log=iters,elapsed=time.monotonic()-t0)
        print('remaining',len(x),data['remaining_pairs'])
        np.savez_compressed(path+'.npz',pairs=self.mod.pairs[i].get(),boxes=x.get())
        Path(path+'.json').write_text(json.dumps(data,indent=2)+'\n')


def run(key,pilot,maxdepth):
    t0=time.monotonic()
    output='runs/r3'+key+('_axis' if pilot==1 else '_testaxis')
    work=Stage(key,'_full',pilot=pilot)
    i,x=work.idx,work.x
    rows=[]
    for j in range(maxdepth+1):
        if not len(i):break
        if j:i,x=split(i,x)
        flags=work.axial(i,x)
        h=cp.bincount(flags,minlength=17).get().tolist()
        take=flags==0
        i,x=i[take],x[take]
        if pilot==1:work.live_check(i,x)
        n=int(cp.unique(i).size)
        rows.append([j,len(i),n,h])
        print(j,len(i),n,h,'elapsed',round(time.monotonic()-t0,2))
        if len(i)>950000:break
    work.save(output,i,x,rows,t0)


if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
