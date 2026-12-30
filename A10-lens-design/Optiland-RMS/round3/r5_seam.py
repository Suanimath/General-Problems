"""Split the real optical camera at the stop vertex plane.
Contact tolerances and the surface of the physical stop are unchanged.
Every input uses q4_core's d-preserving material coordinates.
"""
from pathlib import Path
import numpy as np
import q4_core as qc
from q4_cpu import CPU
from functools import lru_cache
import subprocess,os,ctypes as ct,sys,time,hashlib
@lru_cache(None)
def kernel():
    src=Path('r5_seam.cpp')
    tag=hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    dst=Path('runs/r5_seam_'+tag+'.so')
    if not dst.exists():
        tmp=dst.with_suffix('.'+str(os.getpid())+'.so')
        subprocess.run(['g++','-march=native','-ffp-contract=off','-fno-fast-math','-fPIC','-O3','-std=c++17',
                         '-shared',str(src),'-o',str(tmp)],check=True)
        tmp.replace(dst)
    f=ct.CDLL(str(dst)).r5cut
    f.argtypes=[ct.c_int]*3+[ct.c_void_p]*5+[ct.c_int]+[ct.c_void_p]*3
    f.restype=None
    return f
class Plane:
    def __init__(self,x,oracle):
        self.x=x.copy();self.F=oracle
        assert oracle.mode==11
        self.nodes=oracle.nodes;self.params=oracle.cfg.copy()
        self.n=oracle.N;self.M=self.n*15
        self.v=self.front(x[None])[0][0]
        self.Y,self.K,ok=self.rear(x[None],self.v,True)
        assert ok[0]
        self.Y=self.Y[0];self.K=self.K[0]
        self.anchor=self.spot(self.Y)
    def trace(self,mode,X,line=None):
        z,g=qc.unpack(X)
        B=len(X);s=0
        if line is None:line=np.zeros(1)
        elif line.ndim==3:
            assert line.shape==(B,self.M,4)
            s=self.M
        else:assert line.shape==(self.M,4)
        args=[np.ascontiguousarray(a,dtype=float)for a in [self.params,z,g,self.nodes,line]]
        out=np.empty((B,self.M,4 if mode==0 else 2))
        K=np.empty((B,self.M,2,4) if mode==2 else (1,))
        ok=np.zeros(B,np.int32)
        assert z.shape==(B,25) and g.shape==(B,6,3)
        kernel()(mode,B,self.n,*[a.ctypes.data for a in args],s,out.ctypes.data,K.ctypes.data,ok.ctypes.data)
        ok=ok.astype(bool);out[~ok]=np.nan
        if mode==2:K[~ok]=np.nan
        return out,K,ok
    def front(self,X):
        y,_,o=self.trace(0,X);return y,o
    def rear(self,X,line,grad=False):
        return self.trace(2 if grad else 1,X,line)
    def spot(self,Y):
        n=self.n;v=Y.reshape(*Y.shape[:-2],5,3,n,2).copy()
        weights=self.nodes[:,2]
        mean=np.einsum('...fkn,n->...f',v[...,1],weights)/3.
        v[...,1]-=mean[...,None,None]
        v*=np.sqrt(weights/15.)[:,None]*1000.
        return v.reshape(*Y.shape[:-2],self.M*2)
    def select(self,U):
        return U.reshape(*U.shape[:-1],5,-1)[...,:6*self.n].reshape(*U.shape[:-1],-1)
    def lenses(self,I):
        J=np.broadcast_to(self.x,(len(I),43)).copy()
        J[:,25:]=qc.h[I].reshape(len(I),18)
        return J
    def combine(self,X):
        B=len(X);U=X.copy();V=X.copy()
        assert np.all(X[:,:25]==self.x[:25])
        U[:,34:]=self.x[34:];V[:,25:34]=self.x[25:34]
        L,q=self.front(U)
        F,_,w=self.rear(np.broadcast_to(self.x,(B,43)),L)
        R,K,u=self.rear(V,self.v,True)
        direct,_,a=self.rear(V,L)
        both=F+R-self.Y
        cross=np.einsum('...ij,...j->...i',K-self.K,L-self.v)
        return [self.spot(v) for v in [direct,both,both+cross]],q&w&u&a,L

def test(tag='r5_seamTest'):
    out=[]
    rng=np.random.default_rng(20261228)
    for key in ['f4n1','f4c']:
        x,I,d=qc.baseline(key)
        a=qc.catalogue
        Z=np.argsort(((qc.h[a][None,:,:]-qc.h[I][:,None,:])**2).sum(-1),axis=1)
        P=a[Z[np.arange(6),rng.integers(1,78,size=(110,6))]]
        P=np.vstack([I[None],P])
        for grid in [5,7,13]:
            F=CPU(d,grid);M=Plane(x,F);X=M.lenses(P)
            (direct,approx,cross),ok,L=M.combine(X)
            diff=[];ids=[]
            for j in np.flatnonzero(ok):
                got=F(X[j],1,9)
                if got is not None:
                    dx=M.select(got[0][0])-direct[j]
                    diff.append(np.linalg.norm(dx));ids.append(int(j))
            assert max(diff)<1.e-7 and len(ids)>=80 and ids[0]==0,(max(diff),len(ids),ids[0])
            assert np.max(abs(M.anchor-direct[0]))<1.e-9
            nu=rng.normal(size=M.v.shape);nu[:,2:]*=.03
            def probe(h):
                y,_,valid=M.rear(x[None],M.v+h*nu)
                assert valid[0];return y[0]
            h=4.e-6
            num=(probe(h)-probe(-h))/(2*h)
            ana=np.einsum('...ij,...j->...i',M.K,nu)
            err=np.linalg.norm(num-ana)/np.linalg.norm(ana)
            assert err<5.e-8
            a0=np.linalg.norm((approx-direct)[ids[1:]],axis=1)
            b=np.linalg.norm((cross-direct)[ids[1:]],axis=1)
            result=dict(key=key,grid=grid,n=M.n,compared=len(ids),unverified=len(P)-len(ids),anchor=np.linalg.norm(M.anchor),
                direct_error=max(diff),dir_error=err,ratio=np.quantile(a0/np.maximum(b,1.e-16),[0,.1,.5,.9,1]).tolist(),
                improved=int((a0>b).sum()),median0=np.median(a0),median1=np.median(b))
            print(result,flush=True);out.append(result)
    qc.save('runs/'+tag+'.json',out)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
