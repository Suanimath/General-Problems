"""Paired test of first-order achromatic transport on literal glass pairs.

A: preserve the d-line surface powers and reduced thicknesses.
B: preserve the axial heights, first reduced thickness and two nonzero
chromatic action moments. Fall back to A when there is no regular sheet.
One real image calculation per ordered pair and arm, followed by identical
budgets at every resolution. Cost is *scheduled* ray evaluations. A highly
invalid design can leave the tracer before all rays have been attempted.
"""
from r3_transport import *
from gpu import cp,grids,merit,optimize,grid
from duty import pace
from atlas import transfer
from hashlib import sha256
import time,sys

module=cp.RawModule(code=Path('r3_transport.cu').read_text(),options=('--std=c++17','--fmad=false'))
EPS=3.e-6
schedule=[(8192,[(12,.09,18),(8,.25,20)]),
          (1024,[(1,.84,23),(9,2.,18)]),
          (128,[(2,5.,23),(3,8.,16)])]


class Batch:
    def __init__(self,key):
        x,ii,s=load(key)
        assert s==10
        self.key=key;self.x=x;self.ii=ii
        self.d=source(key)[0]
        self.g,self.zz,self.anchor,self.params=map(cp.asarray,(G,x,G[ii,1],self.d))
    def start(self,p):
        n=len(p)
        z=cp.empty((2,n,9));code=cp.empty(n,dtype=cp.int32)
        pace(cp)
        module.get_function('match')(((n+127)//128,),(128,),(self.g,cp.asarray(p,dtype=cp.int32,order='C'),
              self.zz,self.anchor,self.params,np.int32(n),z,code))
        return z,code
    def validate(self,p):
        pp=np.vstack((self.ii[None,:],p[::max(1,len(p)//192)]))
        z,code=self.start(pp)
        z=z.get();code=code.get()
        err1=float(np.max(abs(z[0]-transfer(self.x,self.ii,pp))))
        assert err1<1.e-10 and code[0]>0
        e=[]
        for k in np.flatnonzero(code):
            v=candidates(self.d,G[pp[k]])
            miss=min(max(abs(y[:7]-z[1,k,:7]))for c,t,y in v)
            e.append(float(miss))
        assert max(e)<1.e-8 and max(abs(z[1,0,:7]-self.x[:7]))<1.e-8
        print('crosscheck',self.key,err1,max(e),'solutions',len(e))
        return dict(dline_error=err1,transport_error=max(e),samples=len(e))
    def screen(self,P,k=8):
        codes=[];proxy=[]
        for j in range(0,len(P),8192):
            p=cp.asarray(P[j:j+8192])
            gg=self.g[p];s=cp.full(len(p),10,dtype=cp.int32)
            z,code=self.start(p)
            xx=[]
            for arm in (0,1):
                pace(cp)
                cost=merit(grids(z[arm],gg,s,k,EPS)[:,0],.09)
                xx.append(cp.sqrt(cost)*1.e3)
            codes.append(code.get())
            proxy.append(cp.stack(xx).get())
        return np.concatenate(codes),np.concatenate(proxy,axis=1)
    def rank(self,P,v,arm,prefix):
        order=np.argsort(v,kind='stable')
        traces=[]
        starts=P[order[:schedule[0][0]]]
        z=self.start(starts)[0][arm].get()
        i=starts
        s=np.full(len(i),10,dtype=np.int32)
        for k,(keep,steps)in enumerate(schedule):
            z,i,s=z[:keep],i[:keep],s[:keep]
            rows=[]
            for j in range(0,len(i),2048):
                sl=slice(j,j+2048)
                rows.append(optimize(z[sl],i[sl],s[sl],steps,EPS,ret=True))
            z,c=[np.concatenate(w)for w in zip(*rows)]
            assert np.isfinite(c).all()
            a=np.argsort(c,kind='stable')
            z,i,s,c=[w[a]for w in (z,i,s,c)]
            q=dict(stage=k,n=len(i),best=float(c[0]),median=float(np.median(c)),steps=steps,
                   pair=[names[t]for t in i[0]],below_1p4=int(np.sum(c<1.4)))
            traces.append(q)
            print('rank',arm,q,flush=True)
        np.savez_compressed('models/'+prefix+str(arm)+'.npz',z=z,i=i,s=s,c=c)
        return traces


def budget(n,k):
    scan=n*9*len(grid(k)[0])
    terms=[scan]
    for keep,steps in schedule:
        s=min(keep,n)
        val=sum(11*count*len(grid(k)[0])for k,mu,count in steps)+len(grid(steps[-1][0])[0])
        terms.append(s*9*val)
    return dict(grid_bundles=terms,total=sum(terms),unit='scheduled field-wavelength-pupil traces per arm incl. zero-weight checks')


def run(key,tag,stride=1):
    t0=time.monotonic()
    tr=Batch(key)
    p=allpairs()
    if V[tr.ii[0]]>V[tr.ii[1]]:p=p[:,::-1]
    p=p[::stride].astype(np.int32,order='C')
    print(cp.cuda.runtime.getDeviceProperties(0)['name'],'ordered',len(p),key)
    valid=tr.validate(p)
    k=8
    counts,cost=tr.screen(p,k)
    print('screen',len(p),time.monotonic()-t0)
    assert np.isfinite(cost).all() and np.all((counts>=0)&(counts<=2))
    assert np.array_equal(cost[0,counts==0],cost[1,counts==0])
    np.savez_compressed('runs/'+tag+'_scan.npz',pair=p,code=counts.astype(np.int8),raw=cost)
    ref=load('r3focus')[1]
    doc=dict(source=key,device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
        checked=valid,stride=stride,n=len(p),screen_grid=k,eps=EPS,screen_mu=.09,
        sha256=sha256(p.tobytes()).hexdigest(),timing_screen=time.monotonic()-t0,
        budget=budget(len(p),k),branch_counts=np.bincount(counts,minlength=3).tolist())
    d=cost[0]-cost[1];hit=counts>0
    doc.update(b_wins_1nm=int(np.sum(d>.001)),a_wins_1nm=int(np.sum(d<-.001)),
        median_gain_on_changed_um=float(np.median(d[hit])))
    print('summary',doc,flush=True)
    rows=[]
    for arm in [0,1]:
        start=time.monotonic()
        c=cost[arm]
        ix=np.flatnonzero(np.all(p==ref,axis=1))
        seed=np.flatnonzero(np.all(p==tr.ii,axis=1))
        first=np.argsort(c,kind='stable')[:8192]
        row=dict(arm=arm,low=float(c.min()),below_2=int(np.sum(c<2.)),below_5=int(np.sum(c<5.)),
            top_changed=int(np.sum(hit[first])),
            reference_rank=int(1+np.sum(c<c[ix[0]]))if len(ix)else None,
            ref_proxy_um=float(c[ix[0]])if len(ix)else None,
            original_proxy_um=float(c[seed[0]])if len(seed)else None)
        print(row)
        if stride==1:row['ranks']=tr.rank(p,c,arm,tag)
        else:doc.pop('budget',None)
        row['seconds']=time.monotonic()-start
        rows.append(row)
    doc.update(arms=rows,elapsed=time.monotonic()-t0)
    Path('runs/'+tag+'.json').write_text(json.dumps(doc,indent=2)+'\n')


if __name__=='__main__':run(sys.argv[1],sys.argv[2],*map(int,sys.argv[3:]))
