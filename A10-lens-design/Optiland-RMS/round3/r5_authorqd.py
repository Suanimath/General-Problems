"""Catalogue variants using the actual public full-covariance CMA emitter.
No author data are restored via pickle, only the pinned NumPy emitter is loaded.
The benchmark geometry, achromatism and all constraints remain those of Optiland.
"""
import os,sys,importlib.util
from r5_qd import *
import r5_qd as base
from types import FunctionType
ROOT=Path(os.getenv("HYPERLENS_ROOT","/tmp/hlpaper-1627/original"))
SRC=ROOT/'optical_rl/qd/_cma.py'
SHA='acaa65c55068b990b3840f28de950c235d44267e95a8b33a7f76bd64b8f3b529'
def emitter_class():
    assert qc.sha(SRC)==SHA
    spec=importlib.util.spec_from_file_location('lensmega_cma',SRC)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.GradientCoefficientCMA
class Bins(Archive):
    def insert(self,X,Y,desc):
        keys=self.index(desc)
        self.scores=scores=np.full(len(X),-np.inf)
        for j,k in enumerate(keys):
            if Y[j,0]>=1.e7 or not np.isfinite(Y[j,0]):continue
            if (desc[j]<self.lo).any() or (desc[j]>self.hi).any():
                self.edge+=1;continue
            k=tuple(np.clip(k,0,self.bins-1));entry=self.map.get(k)
            val=float(Y[j,0])
            fit=-.001*val
            if entry is None:
                self.map[k]=len(self.data)
                self.data.append((X[j].copy(),Y[j].copy()))
                scores[j]=fit+20./(1.+np.exp(np.clip(-(fit+1.)*.5,-600,600)))
            elif val<self.data[entry][1][0]:
                self.data[entry]=(X[j].copy(),Y[j].copy())
                scores[j]=fit
            self.best=min(self.best,val)
        return np.argsort(-scores,kind='stable'),int(np.isfinite(scores).sum())
class Official:
    def __init__(self,ctx):
        self.ref=ctx
        self.f=emitter_class()(dim=1+len(ctx.D),seed=ctx.seed,sigma=.5,population_size=24)
        self.record=np.inf;self.bad=0
        coords=ctx.glasses[ctx.U]
        self.lo=coords.min(0);self.hi=coords.max(0)
        self.s=np.tile((self.hi-self.lo)*.5,6)
    def reset(self):
        self.f.reset();self.record=np.inf;self.bad=0
    def sample(self,g,rng):
        self.raw=self.f.ask(24)
        c=self.raw.copy();c[:,0]=-abs(c[:,0])
        self.weighted=c;self.rawg=g
        a=g*self.s;d=a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1.e-30)
        return .1*(c@d)*self.s
    def select(self,order):
        ctx=self.ref;archive=ctx.archive
        self.f.tell(self.raw,archive.scores)
        if self.record>archive.best+.001:self.record=archive.best;self.bad=0
        else:self.bad+=1
        if self.f.should_restart()[0] or self.bad>=50:
            self.reset()
            ctx.ledger['emitter_reset']+=1
        return order[:12],np.ones(12)/12


class Adaptive(Context):
    def __post_init__(self):
        name=self.arm
        self.arm={'grid':'seidel','grid1':'single','astig':'colour','metric':'seidel','metricFC':'colour','metricSys':'system'}[name]
        super().__post_init__()
        self.kind=name
        self.use_metric=name.startswith('metric')
        A=self.archive
        bins=np.array([512,512]) if name in ['grid','metric'] else A.bins
        self.archive=Bins(A.lo,A.hi,bins)
        self.opt=Official(self)
        self.arm=name
    def restart(self):
        self.stale=self.dry=0;self.opt.reset()
        self.ledger['restarts']+=1
        self.center=self.x.copy();self.cenID=self.initial.copy()
    def batch(self,deadline=float('inf')):
        if self.archive.data:
            z=self.archive.restart(self.rng)
            self.center=z[:43].copy();self.cenID=z[43:].astype(np.int64)
        else:
            self.center=self.x.copy();self.cenID=self.initial.copy()
        # CMA and archive determine the next parent. The parent substitution
        # of the original competition pilot is ignored after this call.
        self.stale=0
        super().batch(deadline)
    def choose(self,delta,model):
        b=self.glasses[self.cenID]
        n=len(delta)
        if self.use_metric:
            # Gauss-Newton optical metric after conditional geometry recovery.
            W=model[1:]@model[1:].T
            tr=np.trace(W)/18
            K=W+np.eye(18)*max(tr*2.e-4,1.e-9)
            g=self.opt.rawg
            v=np.linalg.solve(K,g.T).T
            d=v/np.maximum(1.e-25,np.sqrt(np.sum(g*v,axis=1)))[:,None]
            step=self.opt.weighted@d
            step/=np.maximum(np.linalg.norm(step,axis=1,keepdims=True),1.e-9)
            size=np.array([.45,1.15,2.3,4.])[(np.arange(n)+self.turn)%4]
            delta=step*size[:,None]
        x=np.clip(b+delta.reshape(n,6,3),self.opt.lo,self.opt.hi)
        bank=self.U[self.Tree.query(x,k=12)[1]]
        I=bank[:,:,0].copy()
        if self.use_metric:
            # Minimise block distances with all possible glasses at each site.
            # Half the population uses pure projection, the other half mixes
            # a direct descent residual with the requested chromatic targets.
            X=self.glasses[self.U]
            r=(self.glasses[I]-x).reshape(n,18)
            y0=model[0];T=(x-b).reshape(n,18)
            extra=np.zeros_like(r)
            extra[1::2]=(T[1::2]@W+y0@model[1:].T)*.35
            for k in self.rng.permutation(6):
                ix=slice(3*k,3*k+3);Q=K[ix,ix]
                u=r@K[:,ix]+extra[:,ix]-self.glasses[I[:,k]]@Q
                s=(2.*u)@X.T+np.sum((X@Q)*X,1)
                I[:,k]=self.U[s.argmin(1)]
                r[:,ix]=self.glasses[I[:,k]]-x[:,k]
            self.ledger['catalogue_distances']+=n*len(X)*6


        for j in range(n):
            for q in range(12):
                if tuple(I[j]) not in self.used:break
                self.ledger['snap_retries']+=1
                k=self.rng.integers(6);I[j,k]=bank[j,k,self.rng.integers(1,12)]
            self.used.add(tuple(I[j]))
        return I
    def shortlist(self,limit):
        if self.kind=='grid1':return sorted(self.candidates.values(),key=lambda c:c[1][0])[:limit]
        return super().shortlist(limit)
def sig2():
    return {**base.sig(),'r5_authorqd.py':qc.sha('r5_authorqd.py'),'hyperlens_cma':SHA}
adapt=FunctionType(base.run.__code__,dict(base.run.__globals__,Context=Adaptive,sig=sig2),base.run.__name__,base.run.__defaults__)
if __name__=='__main__':
    adapt(*sys.argv[1:])

