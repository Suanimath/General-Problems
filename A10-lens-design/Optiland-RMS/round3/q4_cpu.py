"""Guarded host fallback for KKT experiments. The CUDA adjoint is translated literally."""
from pathlib import Path
import ctypes as ct,sys,subprocess,time
import numpy as np
from q4_core import *

def build():
    s=Path('adjoint.cu').read_text()
    p=s[s.index('extern "C" __global__ void prepare'):s.index('extern "C" __global__ void chain')]
    p=p.replace('extern "C" __global__ void prepare(','static inline void prepare(int j,double step,')
    p=p.replace('int j=blockIdx.x*blockDim.x+threadIdx.x;','')
    p=p.replace('double','long double').replace('2e-7','step')
    r=s[s.index('struct V'):s.index('extern "C" __global__ void prepare')]+s[s.index('D double relative'):s.index('// Shift and weight')]
    r=r.replace('extern "C" __global__ void rays(','static inline void rays(int j,')
    r=r.replace('int j=blockIdx.x*blockDim.x+threadIdx.x;','')
    final=Path('q4_adj.cpp').read_text().replace('// PREPARE',p).replace('// RAYS',r)
    subprocess.run(['g++','-std=c++17','-march=native','-ffp-contract=fast','-O3','-fno-math-errno','-fPIC','-x','c++','-shared','-o','q4_adj.so','-'],input=final,text=True,check=True)

@lens.lru_cache(1)
def optlib():
    obj=ct.CDLL('./q4_adj.so')
    p=ct.c_void_p;i=ct.c_int
    obj.q4raw.argtypes=[p,p,i,p,i,i,i,p,p,p,p,p]
    obj.q4final.argtypes=[p,p,i,i,p,p,p,p,p]
    return obj

class CPU:
    def __init__(self,d,k=7,nodes=None):
        conf=cfg(d)
        self.cfg=np.asarray([d.get('efl',49.500002),conf['fno'],conf['gap'],conf['reserve'],conf['rim_scale'],conf['rim_extra']])
        self.nodes=lens.grid(k)[0] if nodes is None else np.ascontiguousarray(nodes,float)
        self.mode=d.get('slot',11)
        self.N=N=len(self.nodes)
        self.raw=np.zeros((45,30*N+12))
        self.rad=np.zeros((12,15*N))
        self.slack=np.zeros((44,40))
        self.T=np.zeros((44,45));self.T[0,0]=1.
        self.S=np.zeros(47)
        self.pred=np.empty((44,30*N+5))
        self.out=np.empty((44,30*N+12))
        self.lib=optlib()
    def __call__(self,x,R=26,it=3):
        assert R in (1,26,44) and x.shape==(43,) and x.flags.c_contiguous and x.dtype==float
        ptr=lambda a:a.ctypes.data
        a=self.raw
        if R!=1:a.fill(0.)
        rc=self.lib.q4raw(ptr(x),ptr(self.cfg),self.mode,ptr(self.nodes),self.N,it,R,
                          ptr(a),ptr(self.T),ptr(self.slack),ptr(self.rad),ptr(self.S))
        if not rc:return None
        if R!=1:
            np.matmul(self.T[:R],a,out=self.out[:R]);a=self.out
        self.lib.q4final(ptr(self.cfg),ptr(self.nodes),self.N,R,ptr(self.S),ptr(self.T),ptr(a),ptr(self.pred),ptr(self.slack))
        return self.pred[:R],self.slack[:R]
def test(k):
    import q4_lagrange as lt
    x,i,d=baseline('fixed2')
    fn=CPU(d,k)
    Y,S=fn(x,44,5)
    r,s,J,C=lt.derivative(x,d,k)
    print('r,s',np.linalg.norm(r),np.linalg.norm(Y[0]),np.max(abs(r-Y[0])),np.max(abs(s-S[0])))
    for n,(m,M) in enumerate([(Y,J.T),(S,C.T)]):
        t=m[1:][free]/metric[free,None]
        print('Jac',n,np.linalg.norm(t-M)/np.linalg.norm(t),np.max(abs(t-M)))
    rr=Y[0].copy();ss=S[0].copy()
    for R in [1,26,44]:
        Y,S=fn(x,R)
        assert np.max(abs(Y[0]-rr))<1.e-7 and np.max(abs(S[0]-ss))<1.e-7
        t=time.monotonic()
        for n in range(75):fn(x,R)
        print('timing',k,R,round((time.monotonic()-t)*1000/75,4))
if __name__=='__main__':
    if sys.argv[1]=='build':build()
    else:
        for k in map(int,sys.argv[1:]):test(k)

