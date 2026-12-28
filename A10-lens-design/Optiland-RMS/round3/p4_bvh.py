"""Compact bounds for pairwise responses in whitened spectral coordinates."""
import os
import ctypes as ct
from pathlib import Path
from functools import lru_cache
import subprocess
import numpy as np
from scipy.spatial import cKDTree

@lru_cache(None)
def engine():
    path=Path('runs/p4_bvh.so')
    if not path.exists() or path.stat().st_mtime<Path('p4_bvh.cpp').stat().st_mtime:
        subprocess.run(['g++','-march=native','-std=c++17','-O3','-fPIC','-shared','p4_bvh.cpp','-o',str(path)],check=True)
    f=ct.CDLL(str(path));P=ct.c_void_p
    f.p4new.argtypes=[ct.c_int,P];f.p4new.restype=P
    f.p4free.argtypes=[P];f.p4free.restype=None
    f.p4query.argtypes=[P,ct.c_int,P,P,P];f.p4query.restype=None
    return f

class Compact:
    def __init__(self,x):
        x=np.ascontiguousarray(x,float)
        assert x.shape[1]==6 and x.size and np.isfinite(x).all()
        self.mins=x.min(0);self.maxes=x.max(0)
        self.lib=engine()
        self.obj=self.lib.p4new(len(x),x.ctypes.data)
    def __del__(self):
        if hasattr(self,'obj'):self.lib.p4free(self.obj)
    def upper(self,t,cut):
        t=np.ascontiguousarray(t,dtype=float)
        assert t.shape==(len(cut),6)
        idx=np.empty(len(t),dtype=np.int32)
        distances=np.require(cut,dtype=float,requirements=['C','O','W'])
        self.lib.p4query(self.obj,len(t),t.ctypes.data,distances.ctypes.data,idx.ctypes.data)
        return distances,idx

def test():
    rng=np.random.default_rng(23419875)
    for n in (13,540,3100,38900):
        u=rng.normal(size=(n,6))@np.diag([200.,20.,2.,1.,.01,.001])
        tree=Compact(u)
        queries=rng.normal(size=(800,6))*np.array([2000.,20.,5.,4.,30.,100.])
        d,k=cKDTree(u).query(queries,k=1,eps=0.,workers=1)
        cut=d*d*rng.uniform(.75,1.25,size=len(d))
        a,j=tree.upper(queries,cut.copy())
        mask=d*d<cut
        assert np.all(j[mask]==k[mask]) and np.all(j[~mask]<0)
        assert np.allclose(a[mask],d[mask]**2,atol=1.e-12,rtol=1.e-12)
        print(n,mask.sum(),'observations')
if __name__=='__main__':test()

