"""Paired GPU measurements with a fast, ray-parallel baseline.
Before comparing timings, test the batched stencil against the earlier one.
Use direct material ranking for all methods, including the original.
"""
from r3_taylor import *
from r3_compact import final_check,EPS as MARGIN
from gpu import optimize
import os


class FastStencil:
    def __init__(self):
        pairs=np.array([(j,l) for j in range(13) for l in range(j)],dtype=np.int32)
        self.pairs=cp.asarray(np.vstack((pairs,np.repeat(np.arange(13,dtype=np.int32)[:,None],2,1))))
        self.step=.001
        z=np.eye(13)*self.step
        v,w=z[pairs[:,0]],z[pairs[:,1]]
        points=np.vstack((np.zeros(13),z,-z,v+w,-v-w,v-w,-v+w))
        self.x=points[:,:7]*SG
        self.u=points[:,7:]*SM
        self.nodes=cp.asarray(grid(3)[0])
        a=np.deg2rad([0.,1.5,3.])
        self.angles=cp.asarray(np.column_stack((np.sin(a),np.cos(a))))
        mod=cp.RawModule(code=Path('model.cpp').read_text()+'\n'+Path('r3_parallel.cu').read_text(),
                  options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
        self.kern,self.reduce=map(mod.get_function,('direct','stencil'))
        self.out=cp.empty((339,len(self.nodes)*18));self.stat=cp.empty(14+169)
        assert len(self.nodes)==63 and len(points)==339 and len(self.pairs)==91
    def build(self,key):
        x,i,s=load(key)
        assert s==10
        p=self.u+spectral(i)
        n,v,z=p.reshape(-1,2,3).transpose(2,0,1)
        d=(n-1.)/np.exp(v)
        g=np.stack((n+d*(1.-z),n,n-z*d),axis=2)
        y=np.tile(x,(len(p),1))
        y[:,:7]+=self.x
        y=transport(y,n,G[i,1])
        N=len(self.nodes)
        self.kern((3*len(p),),(192,),(cp.asarray(y),cp.asarray(g),self.nodes,self.angles,
                                   np.int32(N),self.out))
        self.reduce((91,),(128,),(self.out,self.pairs,np.int32(N*18),np.float64(self.step),self.stat))
        a=self.stat.get()
        return a[:1],a[1:14],a[14:].reshape(13,13),0.,len(p)*9*N


class Matched:
    def __init__(self,order=4):
        self.fd=FastStencil()
        self.rank=Rank()
        self.series=Series(order)
        self.order=order
    def get(self,key,label):
        if label=='finite':
            return self.rank.propose(key,self.fd.build(key))
        if label=='tangent':
            x,p,q=self.rank.propose(key,self.series.jet.hessian(key))
            q['reverse']=q['labels']
            return x,p,q
        if label=='historical':
            return self.rank.propose(key,build(key))
        if label.startswith('order'):
            return self.series.synth(self.rank,key,int(label[5:]))
        raise KeyError(label)
    def test(self,keys):
        ref=np.load('models/r3compact.npz')
        index=[]
        for j,key in enumerate(keys):
            pace(cp)
            x=self.fd.build(key);y=build(key)
            for conf in [x,y]:assert conf[-1]==192213
            rel=lambda a,b:np.linalg.norm(a-b)/np.linalg.norm(a)
            hdiff=[rel(x[0],y[0]),rel(x[1],y[1]),rel(x[2],y[2]+y[3])]
            assert max(hdiff)<2.e-6
            a,p,d=self.rank.propose(key,x)
            b,u,_=self.rank.propose(key,y)
            assert np.array_equal(u,p)
            err=np.linalg.norm(((a-b)[:,:7])/SG,axis=1)
            assert np.max(err)<1.e-2
            zz,ix,q=self.get(key,'order4')
            ids=ref['i'][16*j:16*j+8]
            assert np.array_equal(ix,p) and np.array_equal(p,ids)
            index.append(dict(key=key,relative_M_g_H=hdiff,initial_shape_discrepancy=list(err),ids=d['pick']))
            print(key,'fast finite errors',hdiff,'max initial deviation',max(err))
        Path('runs/r3parallel_check.json').write_text(json.dumps(index,indent=2)+'\n')


def once(method,key,label,steps=0):
    x,p,info=method.get(key,label)
    slots=np.full(len(p),10,dtype=np.int32)
    if steps:
        x=optimize(x,p,slots,[(2,.8,steps)],eps=MARGIN)
    z,r,v=final_check(x,p,slots)
    return z,p,r,v,info


def timed(method,key,label,steps=0):
    # Each isolated solve receives an idle interval outside the timer.
    start=cp.cuda.Event();end=cp.cuda.Event()
    cp.cuda.Stream.null.synchronize()
    pace(cp)
    t0=time.perf_counter()
    start.record()
    z,p,r,v,info=once(method,key,label,steps)
    end.record();end.synchronize()
    dt=time.perf_counter()-t0
    ok=np.flatnonzero(v<=0.)
    ix=ok[np.argmin(r[ok])]if len(ok)else None
    return dict(key=key,method=label,steps=steps,wall_ms=1.e3*dt,
                stream_ms=cp.cuda.get_elapsed_time(start,end),rms=float(r[ix])if ix is not None else None,
                index=int(ix)if ix is not None else None,labels=info['labels'],reverse=info.get('reverse',0))


def warm(m,keys,arms):
    for arm in arms:
        once(m,keys[0],arm)
        pace(cp)


def run(repeats=7):
    m=Matched()
    arms=['finite','tangent','order2','order3','order4']
    m.test(KEYS)
    warm(m,KEYS,arms)
    rows=[]
    device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
    for rep in range(repeats):
        for a,key in enumerate(KEYS):
            for j in range(len(arms)):
                arm=arms[(a+j+rep)%len(arms)]
                r=timed(m,key,arm)
                rows.append(dict(rep=rep,**r))
        print(rep,'median wall ms',*[round(float(np.median([r['wall_ms']for r in rows
                 if r['method']==arm and r['rep']==rep])),3)for arm in arms])
    Path('runs/r3parallel.json').write_text(json.dumps(dict(device=device,tf32=os.getenv('NVIDIA_TF32_OVERRIDE'),
        repeats=repeats,arms=arms,rows=rows),indent=2)+'\n')


if __name__=='__main__':run(*(map(int,sys.argv[1:])))
