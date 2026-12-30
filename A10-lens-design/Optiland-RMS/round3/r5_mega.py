"""Archive and mirrored-coefficient CMA-MEGA, independent reading of Algorithm 1."""
import numpy as np

class Emitter:
    def __init__(self,n=3,p=24):
        self.n=n;self.p=p
        w=np.log((p+1)/2)-np.log(np.arange(1,p//2+1))
        self.w=w/w.sum();self.mu=mu=1/(self.w@self.w)
        self.cc=(4+mu/n)/(n+4+2*mu/n)
        self.cs=(mu+2)/(n+mu+5)
        self.c1=2/((n+1.3)**2+mu)
        self.cm=min(1-self.c1,2*(mu-2+1/mu)/((n+2)**2+mu))
        self.damping=1+2*max(0,np.sqrt((mu-1)/(n+1))-1)+self.cs
        self.chi=np.sqrt(n)*(1-1/(4*n)+1/(21*n*n))
        self.reset()
    def reset(self):
        self.C=np.eye(self.n);self.a=np.zeros(self.n);self.h=np.zeros(self.n);self.k=np.zeros(self.n)
        self.s=1.;self.age=0
    def state(self):
        return np.r_[self.C.ravel(),self.a,self.h,self.k,self.s,self.age]
    def restore(self,state):
        n=self.n
        self.C=state[:n*n].reshape(n,n).copy()
        self.a,self.h,self.k=state[n*n:-2].reshape(3,n).copy()
        self.s=state[-2];self.age=int(state[-1])
    def sample(self,g,rng):
        norms=np.linalg.norm(g,axis=1)
        G=g/np.maximum(norms,1.e-24)[:,None]
        G[0]*=-1.
        d,v=np.linalg.eigh(self.C)
        d=np.sqrt(np.maximum(d,1e-15))
        self.W=(v/d)@v.T
        self.coef=self.a+self.s*((rng.standard_normal((self.p,self.n))*d)@v.T)
        self.coef[:,0]=abs(self.coef[:,0])
        return self.coef@G
    def select(self,idx):
        # Positive-weight CMA-ES in coefficient space. Evaluation clips
        # parameters, not coefficients, apart from mirroring the first.
        cs=self.cs;cc=self.cc;c1=self.c1;cm=self.cm;w=self.w;n=self.n
        chosen=idx[:len(w)];b=self.coef[chosen]
        y=(b-self.a)/self.s
        v=w@y;self.a=w@b
        self.age+=1
        self.h=(1-cs)*self.h+np.sqrt(cs*(2-cs)*self.mu)*(self.W@v)
        length=np.linalg.norm(self.h)
        use=length/np.sqrt(1-(1-cs)**(2*self.age))<(1.4+2/(n+1))*self.chi
        self.k=(1-cc)*self.k+np.sqrt(cc*(2-cc)*self.mu)*use*v
        self.C=((1-c1-cm+c1*(1-int(use))*cc*(2-cc))*self.C+
                c1*np.outer(self.k,self.k)+cm*(y.T*w)@y)
        self.s=float(np.clip(self.s*np.exp(cs/self.damping*(length/self.chi-1)),1.e-7,10.))
        return chosen,w

class Archive:
    def __init__(self,lo,hi,bins):
        self.lo=np.array(lo);self.hi=np.array(hi);self.bins=np.array(bins,np.int64)
        assert self.lo.shape==self.hi.shape==self.bins.shape and (self.hi>self.lo).all()
        self.steps=self.bins/(self.hi-self.lo)
        self.map={};self.data=[];self.best=float('inf');self.edge=0
    def index(self,D):
        return np.floor((D-self.lo)*self.steps).astype(np.int64)
    def insert(self,X,Y,desc):
        keys=self.index(desc)
        classes=np.full(len(X),-2.)
        advantage=-Y[:,0].copy()
        for j,k in enumerate(keys):
            if Y[j,0]>=1e7 or not np.isfinite(Y[j,0]):continue
            if (k<0).any() or (k>=self.bins).any():
                self.edge+=1
                continue
            o=tuple(k);i=self.map.get(o)
            val=float(Y[j,0])
            if i is None:
                self.map[o]=len(self.data);self.data.append((X[j].copy(),Y[j].copy()))
                classes[j]=2.;self.best=min(self.best,val)
            else:
                delta=self.data[i][1][0]-val
                advantage[j]=delta
                classes[j]=1. if delta>0 else 0.
                if delta>0:self.data[i]=(X[j].copy(),Y[j].copy());self.best=min(self.best,val)
        return np.lexsort((Y[:,0],-advantage,-classes)),int(np.sum(classes>0))
    def dump(self,d):
        return dict(keys=np.asarray(list(self.map),dtype=np.int64).reshape(-1,len(self.bins)),
                    values=np.array([np.r_[x,y]for x,y in self.data]) if self.data else np.empty((0,d)),
                    edge=self.edge,lo=self.lo,hi=self.hi,bins=self.bins)
    def load(self,save,d):
        self.map={tuple(k):j for j,k in enumerate(save['keys'])}
        self.data=[(q[:d],q[d:])for q in save['values']]
        self.best=min((t[1][0]for t in self.data),default=float('inf'))
        self.edge=int(save['edge'])
    def restart(self,rng):
        return self.data[rng.integers(len(self.data))][0].copy()
    def top(self,count=500):
        return sorted(self.data,key=lambda pair:pair[1][0])[:count]

