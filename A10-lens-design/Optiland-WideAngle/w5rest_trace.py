"""Count true rays and shooting iterations in unmodified wide-angle kernels.

Instrumentation is local to this executable. Only counter increments are
inserted in temporary source in memory, never in rays.cpp or wave.cpp.
"""
from pathlib import Path
from collections import Counter
from types import FunctionType
import ctypes as ct, numpy as np, subprocess,hashlib,os,sys
import optimize as opt
import optical as xyz
from w5rest_chart import ROOT,put,Anchor,ABS,N,NAMES
import s4_lagrange as lag
PREFIX=r'''static unsigned long long cnt[5]={};
extern "C" void count5(unsigned long long* x){
 for(int i=0;i<5;i++){x[i]=cnt[i];cnt[i]=0;}
}
'''
def source(key):
    s=PREFIX+Path(key+'.cpp').read_text()
    def add(tok,tail):
        nonlocal s
        assert s.count(tok)==1,tok
        s=s.replace(tok,tok+tail)
    add('for(int j=0;j<count;j++){','cnt[0]++;')
    add('for(int attempt=0;attempt<13;attempt++){','cnt[1]++;')
    add('const double *f=face+5*i;' if key=='rays' else 'double c=a[i],d=a[i+16],n1=n[i],eta=prev/n1;','cnt[2]++;')
    add('done=true;', 'cnt[3]++;')
    if key=='wave':add('for(int l=-2;l<M;l++){','cnt[4]++;')
    return s
def bind(f,**kw):
    return FunctionType(f.__code__,dict(f.__globals__,**kw),f.__name__,f.__defaults__,f.__closure__)
def sofile(key):
    return ROOT/(key+'_'+hashlib.sha256(source(key).encode()).hexdigest()[:14]+'.so')
def build():
    ROOT.mkdir(exist_ok=True)
    for key in ('wave','rays'):
        out=sofile(key)
        if out.exists():continue
        tmp=out.with_suffix('.%d.so'%os.getpid())
        subprocess.run(['g++','-std=c++17','-O3','-march=native','-fPIC','-shared','-x','c++','-','-o',str(tmp)],
                       input=source(key).encode(),check=True)
        tmp.replace(out)
def readlib(key):
    lib=ct.CDLL(str(sofile(key)))
    lib.count5.argtypes=[ct.c_void_p];lib.count5.restype=None
    names=('beam',) if key=='rays' else ('slope','spectrum','attenuation')
    for f in names:
        a=getattr(lib,f);old=getattr(xyz.lib if key=='rays' else opt.wave,f)
        a.argtypes=old.argtypes
    return lib
class Kernel:
    def __init__(self):
        self.wave=readlib('wave');self.rays=readlib('rays')
        self.raw=bind(opt.raw,wave=self.wave)
        self.beam=bind(xyz.beam,lib=self.rays)
        self.otf=bind(opt.otf,raw=self.raw)
        self.mtf=bind(xyz.mtf,beam=self.beam)
        self.drain()
    def drain(self):
        c=Counter()
        for k,lib in [('AD',self.wave),('XYZ',self.rays)]:
            q=np.empty(5,np.uint64);lib.count5(q.ctypes.data)
            for n,a in zip(('started','aims','surface_steps','completed','AD_columns'),q):
                c[k+'_'+n]=int(a)
        return c

def project(x,contacts):
    y=x.copy();y[31]=0.
    for e in contacts:
        a=2*e-1
        y[a+1]=y[a];y[16+a]=0.
    return y

def physical_config(y,I,contacts):
    assert 3 in contacts or np.all(y[21]>0.)
    z=project(y,contacts)
    s,j,R=xyz.prescription(z[:33],I,13,*z[33:35],atten=False)
    s[::2,5:]=ABS[I]
    # Delete the old slot of a shared physical surface. Its second slot
    # already has the right output medium and the right propagation length.
    remove=[2*e-1 for e in contacts]
    for a in remove:assert s[a,1]==0. and s[a,0]==s[a+1,0]
    s=np.delete(s,remove,axis=0)
    j-=sum(a<j for a in remove)
    assert s.shape==(16-len(contacts),8)
    return s,j,R

def normalized(phys,ids,src):
    # preserve submitted sensor position; z[32] is defocus in normalized coordinates
    a=phys
    n=N[ids,1]
    A=1.;C=0.
    for i in range(16):
        u=n[i//2]
        C-=(1-2*(i%2))*(u-1.)*a[i]*A
        if i!=15:A+=C*a[16+i]/(1. if i%2 else u)
    return np.r_[100.*a[:16],a[16:31],0.,20.*(a[31]+A/C),src.z['efl'],src.z['fno']]

def validate(key='s4ash'):
    assert os.sched_getaffinity(0)=={20} and os.nice(0)>=15
    build()
    k=Kernel()
    base=Anchor(key);I=base.ids
    z=np.r_[base.z['z'],base.z['efl'],base.z['fno']]
    x=normalized(base.a,I,base)
    np.testing.assert_allclose(opt.ph(x,I,13)[:34],base.a[:34],rtol=0.,atol=2.e-11)
    s,j,R=physical_config(x,I,[3])
    idx=np.ones((3,16));idx[:,::2]=N[I].T;idx[:,5]=idx[:,4]
    ab=np.zeros((3,16));ab[:,::2]=ABS[I].T;ab[:,5]=ab[:,4]
    p=np.vstack(([[0.,0.],[0.,1.],[0.,-1.],[1.,0.],[-1.,0.]],opt.grid(1)[1:-3,:2]))
    diff=[];h=opt.ph(x,I,13);err=0.
    for w in range(3):
        for field in (0.,10.,20.,30.):
            q=k.raw(h,13,idx[w],ab[w],field,p,22)
            q0=opt.raw(h,13,idx[w],ab[w],field,p,22)
            a=k.beam(s,j,R,field,w,p)
            b=xyz.beam(s,j,R,field,w,p)
            err=max(err,float(abs(q-q0).max()),float(abs(a-b).max()))
            a[:,5]=np.log(a[:,5])
            diff.append(float(np.max(abs(q[:,:6,0]-a[:,:6]))))
    cnt=k.drain()
    assert cnt['AD_started']==cnt['XYZ_started']==12*len(p)==cnt['AD_completed']==cnt['XYZ_completed']
    assert max(diff)<7.e-10 and err<2.e-8,(max(diff),err)
    actual=k.mtf((s,j,R),256)
    score=actual['score'][0]
    assert abs(score-read_score(key))<2.e-10
    d=dict(key=key,kernel_error=err,geometry_error=max(diff),count=cnt,replay=score,check=k.drain())
    put(ROOT/(key+'_kernel.json'),d)
    print(d)
def read_score(key):
    from w5rest_chart import read
    return read('models/'+key+'.report.json')['score']
if __name__=='__main__':validate(*sys.argv[1:])
