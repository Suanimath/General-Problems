"""A six-dimensional joint pricing oracle for exact-order glass mixtures."""
from d4_opt import *
from duty import pace
Hglass=G@C.T
def center(i):return Hglass[np.asarray(i)].reshape(-1,6)
class Price:
    def __init__(self,side,gpu=True):
        self.side=int(side);self.gpu=gpu;self.calls=0
        if gpu:
            import cupy as cp
            self.cp=cp
            self.fn=cp.RawKernel(Path('d4_price.cu').read_text(),'minimize_pair',options=('--std=c++17','--fmad=false'))
            self.g=cp.asarray(np.column_stack((Hglass[unique],V[unique])))
            self.m=len(unique)
            self.k=cp.empty(self.m);self.j=cp.empty(self.m,cp.int32)
    def all(self,x,grad,Q):
        G0=Hglass[unique]
        white=(V[unique][None,:]-V[unique][:,None])*self.side>0.
        a=G0-x[:3];b=G0-x[3:]
        e=a@grad[:3]+np.sum(a*(a@Q[:3,:3]),1)
        f=b@grad[3:]+np.sum(b*(b@Q[3:,3:]),1)
        E=2.*a@Q[:3,3:]@b.T+e[:,None]+f[None,:]
        E[~white]=1.e100
        return E
    def run(self,x,grad,Q,keep=12):
        assert np.max(abs(Q-Q.T))<1.e-11
        self.calls+=1
        if self.gpu:
            cp=self.cp
            par=cp.asarray(np.r_[x,grad,Q.ravel()].astype(float))
            pace(cp)
            self.fn((self.m,),(256,),(self.g,np.int32(self.m),par,np.int32(self.side),self.k,self.j))
            values=self.k.get();col=self.j.get()
        else:
            v=self.all(x,grad,Q);values=v.min(1);col=v.argmin(1)
        top=np.argsort(values)[:keep]
        return values[top],np.stack([unique[top],unique[col[top]]],1)

def check(tag='d4Price'):
    rng=np.random.default_rng(826783)
    stats=[];tic=time.monotonic()
    for side in (1,-1):
        E=Price(side)
        for b in range(5):
            d=rng.normal(size=(8,6));Q=d.T@d*.031
            anchor=G[rng.choice(unique,2)]@C.T
            a=anchor.ravel()
            g=rng.normal(size=6)*.1
            pair=E.all(a,g,Q);candidates,k=E.run(a,g,Q)

            diff=center(k)-a
            test=diff@g+np.sum(diff*(diff@Q),1)
            err=max(float(np.max(abs(test-candidates))),float(abs(pair.min()-candidates[0])))
            assert err<5.e-12 and np.all((V[k[:,1]]-V[k[:,0]])*side>0.)
            stats.append(dict(side=side,anchor=a.tolist(),price=g.tolist(),arg=k[0].tolist(),
                minimum=float(candidates[0]),gap=err))
    record=dict(test=stats,elapsed=time.monotonic()-tic,n=len(unique),device=E.cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
    print('verified',len(stats),max(row['gap']for row in stats),record['elapsed'])
    P.joinpath(tag+'_test.json').write_text(json.dumps(record,indent=1)+'\n')
if __name__=='__main__':check(*sys.argv[1:])

