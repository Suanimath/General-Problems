"""Reference sixlet for the quantitative HyperLens audit. CPU double precision."""
import numpy as np
import ctypes as ct, itertools, subprocess, time, sys, hashlib, json, os
from pathlib import Path
from functools import lru_cache
from scipy.optimize import minimize
K=37
names='L S2 S3 EFL fno radius k BFD spherical coma astig petzval distortion eflpen fpen invpen intpen weightedRMS eq6 invalid hard_invalid rays hits minAir mm0 mm1 mm2 revhits replay'.split()
assert len(names)==29
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def save(f,x):
    tmp=Path(f).with_suffix('.temp')
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
    tmp.replace(f)
def build():
    subprocess.run('g++ -fPIC -shared -std=c++17 -O3 -march=native -fno-math-errno -Wall -Wextra r5_hlens.cpp -o runs/r5_hlens.so'.split(),check=True)
@lru_cache(None)
def library():
    a=ct.CDLL('./runs/r5_hlens.so')
    a.hlens.argtypes=[ct.c_int]*4+[ct.c_void_p]*4
    a.hlens.restype=ct.c_int
    return a
@lru_cache(None)
def pupil(r):
    j=np.arange(r); angles=j*(np.pi*(3.-np.sqrt(5.)))
    return np.column_stack([np.sin(angles),np.cos(angles)])*np.sqrt((j+.5)/r)[:,None]
class Model:
    def __init__(self,form=0,mode=0,nr=256):
        self.form=form;self.mode=mode;self.nr=nr;self.count=np.zeros(8,np.int64)
    def __call__(self,x,grad=False):
        a=np.asarray(x,dtype=np.float64).reshape(-1,K)
        a=np.ascontiguousarray(a)
        n=len(a);y=np.empty((n,len(names)));g=np.empty((n,3,K)) if grad else None
        ok=library().hlens(self.form,self.mode,n,self.nr,pupil(self.nr).ctypes.data,a.ctypes.data,y.ctypes.data,g.ctypes.data if grad else None)
        assert np.isfinite(y).all() and (g is None or np.isfinite(g).all())
        self.count+=np.array([n,n*grad,n-ok,*y[:,[21,22,28,27]].sum(0),int((y[:,20]>.2).sum())],np.int64)
        if x.ndim==1:return y[0] if g is None else (y[0],g[0])
        return y if g is None else (y,g)
counts='evaluations gradients paraxial_fail forward_rays forward_hits adjoint_replayed_rays replay_hits hard_loss_gt20pct'.split()
def tests():
    build();doc=[]
    rng=np.random.default_rng(819)
    for form in [0,1,2]:
        m=Model(form,6)
        x=rng.uniform(-.35,.35,(17,K))
        if form:x[:,:12]*=.25
        x[0]=0.
        y,G=m(x,True)
        assert np.allclose(y[:,:27],m(x)[:,:27],rtol=2e-10,atol=1e-11)
        assert np.all(y[:,0]<1.e7)
        for j in [0,3,8]:
            h=rng.normal(size=(23,K));h/=np.linalg.norm(h,axis=1)[:,None]
            a=(m(x[j]+1e-6*h)[:,:3]-m(x[j]-1e-6*h)[:,:3])/(2.e-6)
            v=G[j]@h.T
            # Check imaging alone after removing the large paraxial penalty.
            b=m(x[j]+1e-5*h);c=m(x[j]-1e-5*h)
            de=(b[:,13:15]-c[:,13:15]).sum(1)/2e-5
            rr=(b[:,15:18]-c[:,15:18]).sum(1)/2e-5
            rel=np.max(abs(v-a.T),axis=1)/np.max(abs(v),axis=1)
            off=float(np.max(abs(rr+de-v[0])))
            print(form,j,y[j,0],y[j,17],rel,off,flush=True)
            assert rel.max()<5e-6 and off<1e-4+1e-8*np.max(abs(v[0]))
            doc.append(dict(form=form,source=j,values=dict(zip(names,y[j])),relative=rel.tolist(),absolute=off))
        t=time.process_time();m(rng.uniform(-1,1,(640,K)))
        print('cost per 100k forward',1e5*(time.process_time()-t)/640,flush=True)
    save('runs/r5_hlFD.json',dict(cpp=sha('r5_hlens.cpp'),binary=sha('runs/r5_hlens.so'),test=doc))
def test():
    import fcntl
    with open('runs/r5_hlens_build.lock','a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        fpath=Path('runs/r5_hlFD.json')
        if fpath.exists() and Path('runs/r5_hlens.so').exists():
            rec=json.loads(fpath.read_bytes())
            if rec['cpp']==sha('r5_hlens.cpp') and rec.get('binary')==sha('runs/r5_hlens.so'):
                print('validated build already available',flush=True)
                return
        tests()
if __name__=='__main__' and sys.argv[1]=='test':test()
