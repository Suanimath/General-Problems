"""DG03. Schott-only model glass *proposals*, rounded to actual catalog triples.
The target and loss are separate from the optical dimensions in J00-J17.
"""
from dgopt import *
from scipy.spatial import ConvexHull

def optics(z):return z[19:].reshape(3,6).T
def material(i):return np.array([19+i,25+i,31+i])

class GlassHull:
    def __init__(self):
        self.index,self.names=catalog()
        n,c,f=self.index.T
        D=f-c
        self.nd=n;self.vd=(n-1.)/D;self.D=D
        self.map=np.c_[n,self.vd]
        self.inv=np.linalg.inv(np.cov(self.map.T))
        mat=np.c_[n,D]
        v=ConvexHull(mat).vertices
        v=np.roll(v,-np.argmin(n[v]))
        j=np.argmax(n[v]);self.lo=mat[v[:j+1]];self.hi=mat[np.r_[v[0],v[:j-1:-1]]]
        require(np.min(np.diff(self.lo[:,0]))>0. and np.min(np.diff(self.hi[:,0]))>0.,'Schott hull')
        self.reg=np.linalg.lstsq(np.c_[np.ones(len(n)),n-1.,D],(n-c)/D,rcond=None)[0]
    def ends(self,n):
        def side(t):
            i=np.clip(np.searchsorted(t[:,0],n,'right')-1,0,len(t)-2)
            m=(t[i+1,1]-t[i,1])/(t[i+1,0]-t[i,0])
            return t[i,1]+(n-t[i,0])*m,m
        return (*side(self.lo),*side(self.hi))
    def variables(self,z):
        n,c,f=optics(z).T
        a,b,h,k=self.ends(n)
        u=np.where(h-a>1.e-10,(f-c-a)/np.maximum(h-a,1.e-12),.5)
        return (np.r_[n,u],np.r_[np.full(6,self.nd.min()),np.zeros(6)],
                np.r_[np.full(6,self.nd.max()),np.ones(6)],np.r_[np.full(6,.04),np.full(6,.18)])
    def decode(self,x,grad):
        n=x[:6];t=x[6:]
        a,b,h,k=self.ends(n)
        D=a+t*(h-a)
        p,q,s=self.reg
        P=p+q*(n-1.)+s*D
        v=np.r_[n,n-P*D,n+(1.-P)*D]
        if not grad:return v,None
        Dn=b+t*(k-b);Dt=h-a
        J=np.zeros((18,12));i=np.arange(6)
        J[i,i]=1.
        J[6+i,i]=1.-q*D-(P+s*D)*Dn
        J[6+i,6+i]=-(P+s*D)*Dt
        J[12+i,i]=J[6+i,i]+Dn
        J[12+i,6+i]=J[6+i,6+i]+Dt
        return v,J
    def distances(self,z,mode='abbe'):
        n,c,f=optics(z).T
        delta=np.c_[n,(n-1.)/(f-c)][:,None,:]-self.map[None,:,:]
        if mode=='abbe':return (100.*delta[:,:,0])**2+delta[:,:,1]**2
        if mode=='mahal':return np.sum((delta@self.inv)*delta,axis=2)
        if mode=='delta':return delta[:,:,0]**2+(12.*(f[:,None]-c[:,None]-self.D))**2
        if mode=='n':return abs(delta[:,:,0])
        raise ValueError(mode)
    def nearest(self,z,mode='abbe'):return self.distances(z,mode).argmin(axis=1)

@lru_cache(1)
def glass():return GlassHull()

def apply_material(z,ids,transport=True):
    """Finite paraxial transport where possible. Caps on the cemented move
    are deliberately approximate and followed by the exact focal pivot."""
    n0=full_indices(z)[0];x=z.copy()
    x[19:]=catalog()[0][ids].T.ravel()
    if not transport:return x
    n=full_indices(x)[0]
    p=np.diff(np.r_[1.,n0])[CURVED]
    q=np.diff(np.r_[1.,n])[CURVED]
    h=np.divide(p,q,out=np.ones_like(p),where=abs(q)>1.e-7)
    h[[3,6]]=np.clip(h[[3,6]],-2.,2.)
    x[:10]=np.where(abs(z[:10]*h)>=.1,z[:10]*h,
          .1*np.where(z[:10]*h>0,1.,np.where(z[:10]*h<0,-1.,np.sign(z[:10]))))
    d=thickness(z)*n/n0
    x[10:18]=np.clip(d[THICK],.251,[20.,50.,20.,20.,20.,20.,50.,20.])
    # Express the old focus offset relative to the candidate's own focal plane.
    x[18]=parax(x)[1]+z[18]-parax(z)[1]
    return x
def legal(v):
    return 'z' in v and v['inside'] and v['smallest']>.255 and v['min_forward']>.255 and v['z'][18]>3.
def run():
    root=DATA/'DG03';guard=Guard(root)
    m=glass()
    cases=[(i,beta) for beta in (.15,0.) for i in (4,5,7,6,1,0,3,2)]
    for pos,(j,beta) in enumerate(cases):
        path=root/f'case_{pos}.json'
        if path.exists():continue
        x=read(DATA/f'DG02/trial_{j}.json')
        z=np.array(x['start']);free=x['free']
        fit=solve(z,free=free,k=5,maxcall=95,beta=beta,guard=guard,model=m,history=True)
        brief(f'{pos} concept',fit)
        modes={}
        if 'z' in fit:
            for mode in ['abbe','delta','mahal']:
                g=m.nearest(fit['z'],mode)
                ex=next((v for v in modes.values() if np.array_equal(g,v['ids'])),None)
                if ex is not None:
                    modes[mode]=dict(**ex,reused=True) if 'reused' not in ex else ex
                    continue
                start=apply_material(fit['z'],g)
                v=solve(start,free=free,k=5,maxcall=75,beta=beta,guard=guard)
                brief(mode,v)
                record=dict(ids=g,start=start,fit=v)
                if legal(v):
                    d=straight(v['z'],g,free=free)
                    record['full_grid']=d
                modes[mode]=record
                guard.tick(pos,len(cases))
        save(path,dict(relaxed=fit,j=j,free=free,beta=beta,modes=modes))
        guard.tick(pos+1,len(cases))
if __name__=='__main__':run()

