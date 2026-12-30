"""First challenge: exact optical momentum matching across refracting S6.

Specialize the independently tested wide-angle ray kernel for 12 physical
slots. Unlike that case, S6 is a glass-to-air surface on E3, followed by an
air gap. E1/E2 or E2/E3 can be joined. So can E4/E5 or E5/E6. There is
always a single physical aperture at S6. Rays are never clipped.
"""
from pathlib import Path
from collections import Counter
from functools import lru_cache
import hashlib,os,subprocess,sys,ctypes as ct
import numpy as np
from r5rest_trace import qc,OUT
from r5rest_link import System
from r5rest_frozen import Fixed

def source():
    t=Path('../../Optiland-WideAngle/w5rest_momentum.cpp').read_text()
    def swap(old,new):
        nonlocal t
        assert t.count(old)==1,old
        t=t.replace(old,new)
    swap('z-a[22]','z-a[17]')
    swap('double prev=back?n[9+w]:1.,abs=back?alpha[9+w]:0.;','double prev=1.,abs=0.;')
    swap('for(int i=back?7:0;i<(back?16:6);i++)','for(int i=back?6:0;i<(back?12:6);i++)')
    swap('if(i==5){hit[6]=hit[5];break;}','if(i==5){break;}')
    swap('x.z-=a[16+i]','x.z-=a[12+i]')
    swap('double nd=back?n[9+w]:n[6+w]','double nd=back?1.:n[6+w]')
    swap('for(int i=0;i<16;i++)rim[i]','for(int i=0;i<12;i++)rim[i]')
    return t
def sofile():return OUT/('moment_'+hashlib.sha256(source().encode()).hexdigest()[:14]+'.so')
def build():
    p=sofile();tmp=p.with_suffix('.%d.so'%os.getpid())
    if p.exists():return
    subprocess.run(['g++','-x','c++','-std=c++17','-O3','-march=native','-fPIC','-shared','-','-o',str(tmp)],
                   input=source().encode(),check=True)
    tmp.replace(p)
@lru_cache(None)
def library():
    lib=ct.CDLL(str(sofile()))
    lib.maps.argtypes=[ct.c_int]*3+[ct.c_void_p]*3+[ct.c_double]+[ct.c_void_p]*3
    lib.counters5.argtypes=[ct.c_void_p];lib.counters5.restype=None
    return lib
def drain():
    a=np.zeros(5,np.uint64)
    library().counters5(a.ctypes.data)
    return Counter({'moment_'+s:int(n) for s,n in zip(('started','aims','surface_steps','completed','invalid'),a)})
ZERO=np.zeros((6,3))
def shoot(back,a,I,mask,R,rows):
    assert not mask&4
    assert a.dtype==np.float64 and a.flags.c_contiguous
    n=np.ascontiguousarray(qc.G[I])
    assert rows.flags.c_contiguous and rows.shape[-1]==8
    out=np.empty((*rows.shape[:-1],16));rim=np.zeros(12)
    code=library().maps(int(back),int(mask),rows.size//8,a.ctypes.data,n.ctypes.data,ZERO.ctypes.data,
                        R,rows.ctypes.data,out.ctypes.data,rim.ctypes.data)
    if code:raise ArithmeticError(code)
    return out,np.sqrt(rim)
def sample(nr,nt):
    u,w=np.polynomial.legendre.leggauss(nr)
    z=np.outer(np.sqrt((1.+u)/2.),np.exp(1j*(np.arange(nt)+.5)*np.pi/nt))
    # Symmetry x>=0; retain +/- y meridional and sagittal rim probes.
    p=np.vstack((np.array([[0.,0.],[0.,1.],[0.,-1.],[1.,0.]]),
                 np.column_stack((z.imag.ravel(),z.real.ravel()))))
    W=np.r_[np.zeros(4),np.repeat(w/(2.*nt),nt)]
    assert abs(W.sum()-1.)<1.e-12
    return p,W

class Basis:
    def __init__(self,key,nr=2,nt=4):
        self.key=key
        self.fix=Fixed(key)
        self.a=a=self.fix.orig
        self.R=R=self.fix.radius;self.I=I=self.fix.I
        self.report=qc.read('models/'+key+'.report.json')
        optic=System(self.report)
        self.fields=np.array([0.,7.,10.,12.,14.])
        self.P,self.W=sample(nr,nt)
        P=self.P
        left=np.zeros((len(self.fields),3,len(P),8))
        left[...,:2]=P;left[...,2]=np.arange(3)[:,None]
        left[...,3]=np.deg2rad(self.fields)[:,None,None]
        stops=np.array(optic.stop)
        left[...,6]=R*P[:,0]/stops[:,0,None]
        left[...,7]=(R*P[:,1]-stops[:,1,None]*np.tan(left[...,3]))/stops[:,0,None]
        self.F,self.Fr=shoot(0,a,I,0,R,left)
        # Cartesian reference detector coordinates from the independent
        # audit, distinct from the two-point spherical shooting system.
        X=np.array([[optic.trace(t,w,P.T)[0].T for w in range(3)]for t in self.fields])
        self.audit_rays=15*len(P)
        common=(X[...,1]@self.W).mean(1)
        Y=np.zeros_like(X);Y[...,1]=common[:,None,None]
        self.target=Y;self.actual=X
        T=R*P*a[5]
        dz=T/np.sqrt(1.-np.square(T).sum(-1,keepdims=True))
        tau=self.F[...,:2]
        g=(dz*tau).sum(-1,keepdims=True)
        b=1.+np.square(dz).sum(-1,keepdims=True)
        vz=(g+np.sqrt(g*g+b*(1.-np.square(tau).sum(-1,keepdims=True))))/b
        U=tau-vz*dz
        self.left=left.copy();self.left[...,6:]=self.F[...,4:6]
        right=left.copy();right[...,4:6]=X;right[...,6:]=U
        self.exact,self.target_rim=shoot(1,a,I,0,R,right)
        right[...,4:6]=Y
        self.B,self.Br=shoot(1,a,I,0,R,right)
        self.right=right.copy();self.right[...,6:]=self.B[...,4:6]
        self.J=self.B[...,10:14].reshape((*self.B.shape[:-1],2,2))
    def center(self,delta):
        v=delta.copy()
        v[...,1]-=(v[...,1]@self.W).mean(-1)[...,None,None]
        return v
    def rms(self,v):
        return float(1.e3*np.sqrt((np.sum(self.center(v)**2,axis=-1)@self.W).mean()))
    def validate(self):
        diff=self.actual-self.target
        x=np.einsum('...ij,...j->...i',self.J,self.F[...,:2]-self.B[...,:2])
        err=float(np.max(abs(self.F[...,:2]-self.exact[...,:2])))
        assert err<2.e-10
        d=float(np.linalg.norm(x-diff)/np.linalg.norm(diff))
        return dict(key=self.key,exact_momentum_error=err,linear_relative=d,
                    rms_um=self.rms(diff),predicted_rms_um=self.rms(x),
                    output_error_um=float(1.e3*np.max(abs(x-diff))),
                    original=self.report['score'],audit_rays=self.audit_rays)
    def pack(self,a,I):
        z=self.fix.z.copy()
        z[:12]=100.*self.fix.scale*a[:12]
        z[12:23]=a[12:23]/self.fix.scale
        return qc.pack(z,qc.G[I])
def validate():
    assert os.sched_getaffinity(0)=={20} and os.nice(0)>=15
    build();drain()
    records=[]
    for key in ('f4n1','f4c','f4gAlt','f4n5'):
        for nr,nt in ((2,4),(8,16),(16,32)):
            b=Basis(key,nr,nt)
            data=b.validate()
            assert np.max(abs(b.pack(b.a,b.I)-b.fix.x))<3.e-9
            if nr==16:assert abs(data['rms_um']**2/625.-data['original'])<1.e-11
            print(key,nr,data,flush=True)
            records.append(dict(nr=nr,nt_half=nt,**data))
    qc.save(OUT/'momentum.json',dict(tests=records,counters=drain()))
if __name__=='__main__':validate()
