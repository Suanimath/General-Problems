"""DG28. Predict scalar OTF from geometric rays by integrating the intercept
along a translated pupil chord. This is a model for screening, not the audit.
"""
from wave_dg import *
from pupil_test import samples
from math import comb,pi
from functools import lru_cache
FREQUENCIES=(50.,100.)
PANEL=[(0,0),(1,0),(1,1),(2,0),(2,1)]
@lru_cache(maxsize=20)
def gauss(n):
    x,w=np.polynomial.legendre.leggauss(n)
    return .5*(1+x),.5*w
def overlap(a,d,n,m):
    # x-frequency exploits x-reflection; y-frequency integrates both signs of y.
    # The polar angle t regularizes the square root at the overlap endpoints.
    t,w=gauss(n);b,mw=gauss(m)
    span=np.arccos(a)
    t=span*(1.-t);c=np.sin(t)
    h=np.cos(t)-a
    S=4./np.pi*span*c[:,None]**2*w[:,None]*mw
    if d==0:
        x=h[:,None]+np.zeros(m);y=c[:,None]*(2.*b-1.)
    else:
        # Split the nonsmooth absolute value in the y support.
        require(n%2==0,'even quadrature')
        t,w=gauss(n//2);t=span*(1.-t);c=np.sin(t)
        h=np.cos(t)-a
        x=np.tile(c[:,None]*b,(2,1))
        y=np.r_[-h,h][:,None]+np.zeros(m)
        S=np.tile(2./np.pi*span*c[:,None]**2*w[:,None]*mw,(2,1))
    return x.ravel(),y.ravel(),S.ravel()
def moment(z,k,a):
    return sum(comb(k,2*j)*z**(k-2*j)*a**(2*j)/(2*j+1) for j in range(k//2+1))
def monomials(x,y,d,axis,order,a=0.):
    xx=lambda k:moment(x,k,a if d==0 else 0.)
    yy=lambda k:moment(y,k,a if d==1 else 0.)
    if axis:
        require(d==0,'radial support')
        return np.array([sum(comb(k,j)*xx(1+2*j)*yy(2*k-2*j) for j in range(k+1))
                         for k in range((order+1)//2)]).T
    return np.array([xx(i)*yy(k-i) for k in range(order+1) for i in range(k+1)
                     if (i+d)%2==1]).T
class Chord:
    def __init__(self,e,f,order=5,n=8,m=8,midpoint=False):
        require(not e.full and np.all(e.weights>0.),'mirror positive')
        self.indices=idx=np.zeros((5,max(e.off,e.axis)),int)
        self.M=M=np.zeros((5,3,2,n*m,idx.shape[1]))
        self.w=w=np.empty((5,3,2,n*m))
        self.sq=e.sq[:,0,0]
        self.f=f;self.nnode=len(e.idx)
        self.yaxis=np.array([d for j,d in PANEL])
        self.degrees=[];self.ranks=[];self.kappa=[]
        for r,(j,d) in enumerate(PANEL):
            ii=np.flatnonzero(e.idx==j)
            idx[r,:len(ii)]=2*ii+d
            u,v=e.bun[3+ii,:2].T
            weights=np.sqrt(e.weights[ii])
            deg=order
            while True:
                D=monomials(u,v,d,j==0,deg)
                if np.linalg.matrix_rank(D)==D.shape[1]:break
                deg-=1;require(deg>=1,'field rank')
            Q=weights[:,None]*D
            V=np.linalg.pinv(Q,rcond=1.e-11)*weights
            self.degrees.append(deg);self.ranks.append(len(V));self.kappa.append(float(np.linalg.cond(Q)))
            for k,lam in enumerate(metadata()['wavelengths']):
                for l,freq in enumerate(FREQUENCIES):
                    a=lam*1.e-6*freq*f/EPD
                    x,y,s=overlap(a,d,n,m)
                    w[r,k,l]=s/3.
                    A=monomials(x,y,d,j==0,deg,0. if midpoint else a)@V
                    M[r,k,l,:,:len(ii)]=A*2.*np.pi*freq
        self.gather=np.arange(3)[None,:,None]*(self.nnode*2)+idx[:,None,:]
        self.polar=self.yaxis[:,None,None,None]
        self.poly_scale=np.repeat(np.tile(self.sq,3),2)
    def evaluate(self,W,gradient=False):
        """W is the 3×nodes×2 matrix relative to the shared centroid,
        flattened on the first three axes, followed by the derivative columns."""
        data=W[:,0][self.gather]
        phi=np.einsum('pklni,pki->pkln',self.M,data)
        c=self.w*np.cos(phi);s=self.w*np.sin(phi)
        C=c.sum(axis=(1,3));S=(s*self.polar).sum(axis=(1,3))
        mag=np.hypot(C,S)
        if not gradient:return mag,None
        O=(S[:,None,:,None]*c-C[:,None,:,None]*s)/np.maximum(1.e-10,mag[:,None,:,None])
        G=np.einsum('pkln,pklni->plki',O,self.M)
        J=np.einsum('plki,pkij->plj',G,W[:,1:][self.gather])
        return mag,J
    def predict(self,z,e):
        Y,_,_=e.real(z,False)
        P=e.polychromatic(Y)[0]
        return self.evaluate(P/self.poly_scale[:,None])[0]
@lru_cache(maxsize=50)
def moments(e,f,order=5,n=8,m=8,midpoint=False):return Chord(e,f,order,n,m,midpoint)
def target(row):
    a=np.array([x['mtf'] for x in row['data'] if round(x['h'],6) in (0.,9.8,14.)])
    return np.stack([a[i,d::2,0] for i,d in PANEL])
def test():
    root=DATA/'DG28';guard=Guard(root)
    inputs=[]
    for source in ['DG20','DG27']:
        for p in sorted((DATA/source/'wave_18_56').glob('*.json')):
            row=read(p)
            i=row['num']
            a=read(DATA/source/f'trial_{i}.json')['full_grid']
            inputs.append((np.array(a['z']),target(row),source,i))
    stats=[]
    for j,(mode,d,mid) in enumerate(product(['4a','5c','6b','7b'],[3,5,7],[False,True])):
        e=samples(mode,5)
        M=moments(e,CODE_F,d,8,8,mid)
        results=[]
        for i,(z,r,src,num) in enumerate(inputs):
            pred=M.predict(z,e)
            results.append(dict(source=src,num=num,target=r,pred=pred))
            guard.tick(i+1,len(inputs)+1)
        err=np.array([x['pred']-x['target'] for x in results])
        mae=np.mean(abs(err),axis=(0,1));maxerr=np.max(abs(err),axis=(0,1))
        t=dict(mode=mode,degree=d,midpoint=mid,degree_used=M.degrees,max_condition=max(M.kappa),
               mae=mae,maxerr=maxerr)
        stats.append(t);print(mode,d,int(mid),M.degrees,mae.round(4),maxerr.round(3),flush=True)
        save(root/f'model_{j}.json',dict(**t,results=results))
    save(root/'summary.json',stats);guard.tick(24,24,True)
if __name__=='__main__':test()
