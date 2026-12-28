"""Forward-over-reverse geometry and material derivatives in binary64.
The CUDA kernel receives optical parameters and a physical tangent vector.
Apply the small paraxial constraint and its pullback on the host.
"""
from r3_metric import *
from r3_compact import KEYS,COUNT,FIXED_F,final_check
from r3_profbase import propose,build
from project import allpairs
from gpu import cp
from functools import lru_cache

EPS=1.e-20


@lru_cache(None)
def kernel():
    return cp.RawModule(code=Path('r3_jet.cu').read_text(),
            options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))


class Jet:
    def __init__(self,k):
        self.xp=np
        p=grid(k)[0][1:-2].copy()
        p[:,:2]*=6.25;p[:,2]/=p[:,2].sum()*3.
        self.p=cp.asarray(p)
        self.angles=cp.asarray(np.sin(np.deg2rad([0.,1.5,3.])))
        self.N=len(p);self.threads=96*((self.N+31)//32)
        assert self.threads<=768
        self.trace=kernel().get_function('tangent')
        self.rays=0
    def evaluate(self,z,g,f,grad='all'):
        assert grad=='all'
        B=len(z)
        c,t,pull=gaussian(z,g,f,np)
        raw=np.column_stack((*c,*t,g.reshape(-1,6)))
        inp=np.stack((raw.real,raw.imag/EPS),axis=2)
        self.rays+=9*self.N*B
        y=cp.empty((B,3,15,2))
        self.trace((B*3,),(self.threads,),(cp.asarray(inp),self.p,self.angles,np.int32(self.N),y))
        val=y.get().sum(axis=1)
        out=val[...,0]+1j*EPS*val[...,1]
        dn=out[:,9:].reshape(B,2,3)
        shape=pull(list(out[:,1:5].T),list(out[:,5:9].T),dn)
        return out[:,0],shape,dn

    def hessian(self,key):
        x,i,s=load(key);assert s==10
        u=np.r_[SG,SM]
        y=np.r_[x[:7],spectral(i)]+1j*EPS*np.diag(u)
        e,g=reduced(self,y[:,:7],y[:,7:],G[i,1],100.+x[8])
        g=.5*g*u
        H=g.imag.T/EPS
        grad=g[0].real
        eps=np.max(abs(.5*e.imag/EPS-grad)/(1.+abs(grad)))
        asym=np.linalg.norm(H-H.T)/np.linalg.norm(H)
        assert eps<2.e-8 and asym<1.e-10,(eps,asym)
        return np.array([e[0].real]),grad,.5*(H+H.T),0.,13*9*self.N

    def shape(self,x,p,f):
        # At fixed materials we can do Newton in the physical coordinates.
        b=len(x)
        s=(x[:,None,:7]+1j*EPS*np.diag(SG)[None]).reshape(-1,7)
        g=np.repeat(G[p],7,axis=0)+0.j
        e,z,dn=self.evaluate(s,g,f)
        q=.5*z.reshape(b,7,7)*SG
        h=q.imag.transpose(0,2,1)/EPS
        return e.reshape(b,7)[:,0].real,q[:,0].real,.5*(h+h.transpose(0,2,1))


class Rank:
    def __init__(self):
        P=allpairs().astype(np.int32,order='C')
        assert len(P)==1125750
        self.p=[P,P[:,::-1].copy()]
        self.cuda=list(map(cp.asarray,self.p))
        g=G[:,1]
        self.table=np.tile(np.column_stack((g,np.log(V),(g-G[:,2])/(G[:,0]-G[:,2]))),(1,2))
        self.n=len(P);self.tiles=(len(P)+1023)//1024
        self.rank=kernel().get_function('predict')
        self.cells=cp.empty(self.tiles*1024);self.v=cp.empty(self.tiles)
    def propose(self,key,config,top=COUNT,check=False):
        M,g,H,R,labels=config
        K,v,U,d=schur(H+R,g)
        a,i,s=load(key);q=spectral(i)
        rev=int(V[i[0]]>V[i[1]])
        params=np.concatenate((M,v,K.ravel(),U.ravel()))
        diff=(self.table-q)/SM
        self.rank((self.tiles,),(256,),(self.cuda[rev],cp.asarray(diff),cp.asarray(params),
                             np.int32(self.n),self.cells,self.v))
        # Stable tie-break by pair position, also in the last tile.
        tile=self.v.get()
        pick=np.argsort(tile,kind='stable')[:top]
        ids=(pick[:,None]*1024+np.arange(1024)).ravel()
        vals=self.cells.reshape(self.tiles,1024)[cp.asarray(pick)].get().ravel()
        vals[ids>=self.n]=np.inf
        order=ids[np.lexsort((ids,vals))[:top]]
        if check:
            full=self.cells[:self.n].get()
            assert np.isfinite(full).all()
            assert np.array_equal(np.argsort(full,kind='stable')[:top],order)
        p=self.p[rev][order]
        z=np.tile(a,(top,1));z[:,:7]+=((spectral(p)-q)/SM@U.T)*SG
        z[:,:7],_=move(z[:,:7],G[p],G[i,1],np)
        z[:,8]=FIXED_F-100.
        return z,p,dict(damping=d,labels=labels,pick=order.tolist())


def newton(jet,x,p,f=FIXED_F,trust=2.):
    e,g,H=jet.shape(x,p,f)
    good=np.isfinite(e)&np.isfinite(g).all(axis=1)&np.isfinite(H).all(axis=(1,2))
    h=H[good]
    if not len(h):return x.copy(),good
    b=g[good]
    w=np.linalg.eigvalsh(h)
    reg=np.maximum(1.e-7-w[:,0],0.)
    step=np.linalg.solve(h+reg[:,None,None]*np.eye(7),-b[...,None])[...,0]
    length=np.minimum(1.,trust/np.maximum(1.e-23,np.linalg.norm(step,axis=1)))
    y=x.copy()
    y[good,:7]+=SG*step*length[:,None]
    return y,good


def run(keys):
    jet=Jet(3);rank=Rank()
    records=[]
    for key in keys:
        pace(cp)
        q,g,H=metric(key,np,3)
        pace(cp)
        M,b,L,_,count=jet.hessian(key)
        rel=lambda a,b:np.linalg.norm(a-b)/np.linalg.norm(a)
        err=[float(abs(M[0]-q['energy'])),float(rel(g,b)),float(rel(L,H))]
        print(key,'errors',err)
        assert max(err)<1.e-8
        ref,p,info=rank.propose(key,(M,b,L,0.,count),check=True)
        pace(cp)
        x,i,_,d=propose(key,COUNT)
        assert np.array_equal(i,p)
        pace(cp)
        z,ix,rep=rank.propose(key,build(key),check=True)
        assert np.array_equal(ix,i) and np.max(abs(z-x))<1.e-8
        row=dict(source=key,errors=err,ids=info['pick'],rms_sequence=[],locked_index=[])
        for step in range(5):
            pace(cp)
            _,r,v=final_check(ref,p,np.full(len(p),10,dtype=np.int32))
            good=np.flatnonzero(v<=0.)
            if len(good):
                idx=good[np.argmin(r[good])]
                best=float(r[idx])
                row['locked_index'].append(int(idx))
            else:
                best=None;row['locked_index'].append(None)
            row['rms_sequence'].append(best)
            if step<4:ref,_=newton(jet,ref,p)
        print(row['rms_sequence'])
        records.append(row)
    Path('runs/r3jet.json').write_text(json.dumps(records,indent=2)+'\n')


if __name__=='__main__':run(sys.argv[1:]or KEYS)
