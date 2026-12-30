"""Bidirectional characteristic matching at the real E3/E4 stop."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
from time import process_time
import os,sys,hashlib,subprocess,ctypes as ct
import numpy as np
from w5rest_chart import ROOT,N,ABS,Anchor,put
from w5rest_trace import physical_config,Kernel,normalized
from w5rest_trace import build as build_kernels
import optical

def cfile():
    return Path('w5rest_momentum.cpp')
def sofile():
    return ROOT/('moment_'+hashlib.sha256(cfile().read_bytes()).hexdigest()[:14]+'.so')
def build():
    ROOT.mkdir(exist_ok=True)
    out=sofile()
    if out.exists():return
    tmp=out.with_suffix('.%d.so'%os.getpid())
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-fPIC','-shared',str(cfile()),'-o',str(tmp)],check=True)
    tmp.replace(out)
@lru_cache(None)
def library():
    lib=ct.CDLL(str(sofile()))
    lib.maps.argtypes=[ct.c_int]*3+[ct.c_void_p]*3+[ct.c_double]+[ct.c_void_p]*3
    lib.counters5.argtypes=[ct.c_void_p];lib.counters5.restype=None
    return lib
def drain():
    a=np.zeros(5,np.uint64)
    library().counters5(a.ctypes.data)
    return Counter({'moment_'+s:int(n) for s,n in zip(('started','aims','surface_steps','completed','failed'),a)})
def shoot(back,a,I,contacts,rows,R=None):
    assert 3 in contacts
    mask=sum(1<<(j-1) for j in contacts)
    n,alpha=N[I],ABS[I]
    assert a.dtype==np.float64 and a.flags.c_contiguous
    assert rows.dtype==np.float64 and rows.flags.c_contiguous and rows.shape[-1]==8
    if R is None:R=a[32]
    out=np.empty((*rows.shape[:-1],16));rim=np.zeros(16)
    code=library().maps(int(back),mask,rows.size//8,a.ctypes.data,n.ctypes.data,alpha.ctypes.data,float(R),rows.ctypes.data,out.ctypes.data,rim.ctypes.data)
    if code:raise ArithmeticError(code)
    return out,np.sqrt(rim)
def snell(p,P,R,c,n):
    X=R*P
    dz=X*c/np.sqrt(1.-(X*X).sum(-1,keepdims=True)*c*c)
    u=p/n
    D=1.+(dz*dz).sum(-1,keepdims=True)
    e=(u*dz).sum(-1,keepdims=True)
    z=(e+np.sqrt(e*e+D*(1.-(u*u).sum(-1,keepdims=True))))/D
    return u-z*dz

def pupil(ring=8):
    assert ring%4==0
    phi=np.arange(ring)*2*np.pi/ring
    circle=np.column_stack([np.cos(phi),np.sin(phi)])
    return np.vstack(([0.,0.],circle,circle*np.sqrt(.5)))
def initial(a,P,fields):
    rows=np.zeros((len(fields),3,len(P),8))
    rows[...,:2]=P
    rows[...,2]=np.arange(3)[:,None]
    rows[...,3]=np.deg2rad(fields)[:,None,None]
    rows[...,6]=rows[...,0]*a[32]/a[35]
    rows[...,7]=(rows[...,1]*a[32]-a[36]*np.tan(rows[...,3]))/a[35]
    return rows
def rear(left,front,a,I,target):
    rows=left.copy()
    rows[...,4:6]=target
    rows[...,6:8]=snell(front[...,:2],left[...,:2],a[32],a[5],N[I[3]][:,None,None])
    return rows

class Basis:
    """One ray-matched reference for a front/rear search."""
    def __init__(self,anchor,K,ring=8,fields=(0.,10.,20.,30.)):
        self.a=anchor.a.copy();self.I=anchor.ids
        self.anchor=anchor
        self.fields=np.array(fields); self.P=pupil(ring)
        self.ring=ring
        a=self.a;I=self.I
        self.left=initial(a,self.P,self.fields)
        self.front,self.fR=shoot(0,a,I,[3],self.left)
        s,j,R=physical_config(normalized(a,I,anchor),I,[3])
        self.ref=np.array([[K.beam(s,j,R,t,w,self.P) for w in range(3)]for t in self.fields])
        self.true_rows=rear(self.left,self.front,a,I,self.ref[...,:2])
        self.true,self.tR=shoot(1,a,I,[3],self.true_rows)
        self.sensor=self.ref[:,1:2,:1,:2]
        self.right=rear(self.left,self.front,a,I,self.sensor)
        self.back,self.bR=shoot(1,a,I,[3],self.right)
        self.left[...,6:8]=self.front[...,4:6]
        self.right[...,6:8]=self.back[...,4:6]
        self.J=self.back[...,10:14].reshape(self.back.shape[:-1]+(2,2))
        self.dtarget=self.ref[...,:2]-self.sensor
        self.dp=self.front[...,:2]-self.back[...,:2]
        self.pred=np.einsum('...ij,...j->...i',self.J,self.dp)
    def validate(self):
        F=self.front;R=self.true;ref=self.ref
        err={
          'true_covector_abs':float(np.max(abs(F[...,:2]-R[...,:2]))),
          'true_atten_abs':float(np.max(abs(np.exp(-.5*(F[...,2]+R[...,2]))-ref[...,5]))),
          'true_opl_mm':float(np.max(abs(F[...,3]+R[...,3]-ref[...,4]))),
          'true_dir_abs':float(np.max(abs(R[...,6:8]-ref[...,2:4]))),
          'aim_mm':float(max(F[...,14].max(),R[...,14].max())),
          'linear_max_mm':float(np.max(abs(self.pred-self.dtarget))),
          'linear_relative_l2':float(np.linalg.norm(self.pred-self.dtarget)/np.linalg.norm(self.dtarget)),
          'stop_radius_mm':float(self.a[32]),
        }
        # Reverse shooting finite differences measure dp / dX. It must
        # invert the analytic dX / dp returned by the rear solver.
        mat=[]
        e=1.e-5
        for j in range(2):
            L=self.right.copy();L[...,4+j]-=e
            U=self.right.copy();U[...,4+j]+=e
            q=shoot(1,self.a,self.I,[3],L)[0]
            r=shoot(1,self.a,self.I,[3],U)[0]
            mat.append((r[...,:2]-q[...,:2])/(2.*e))
        prod=self.J@np.stack(mat,-1)
        err['dXdp_dpdx_abs']=float(abs(prod-np.eye(2)).max())
        assert err['true_covector_abs']<2.e-10 and err['true_opl_mm']<2.e-9
        assert err['true_atten_abs']<2.e-10 and err['true_dir_abs']<2.e-10
        assert err['dXdp_dpdx_abs']<2.e-5
        return err

def validate(key='s4ash'):
    assert os.sched_getaffinity(0)=={20} and os.nice(0)>=15
    build();build_kernels()
    b=Anchor(key);k=Kernel();drain()
    t=process_time();work=[]
    for ring in (4,12,32):
        p=Basis(b,k,ring)
        err=p.validate()
        work.append(dict(ring=ring,**err))
        print(ring,err,flush=True)
    cnt=k.drain();cnt.update(drain())
    put(ROOT/(key+'_momentum.json'),dict(at_anchor=key,checks=work,cpu=process_time()-t,counters=cnt))
if __name__=='__main__':validate(*sys.argv[1:])
