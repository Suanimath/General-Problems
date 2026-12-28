"""Portable direct doublet kernels, built only under runs/."""
from d4_front import *
from pathlib import Path
import ctypes as ct,subprocess,os
NC=25
@lru_cache(None)
def kernel():
    src=Path('d4_native.cpp')
    fp=hashlib.sha256(src.read_bytes()).hexdigest()[:14]
    dst=Path('runs/d4_native_'+fp+'.so')
    if not dst.exists():
        target=dst.with_suffix('.'+str(os.getpid())+'.so')
        subprocess.run(['g++','-std=c++17','-fno-fast-math','-ffp-contract=off','-O3','-march=native','-fPIC','-shared',str(src),'-o',str(target)],check=True)
        target.replace(dst)
    lib=ct.CDLL(str(dst))
    p,j,d=ct.c_void_p,ct.c_int,ct.c_double
    lib.d4_trace.argtypes=[p,p,p,j,j,d,d,p,p,j]
    return lib

@lru_cache(None)
def nodes(n,m,full=False):
    t,w=np.polynomial.legendre.leggauss(n)
    a=np.arange(m)*2.*np.pi/m if full else np.arange(m+1)*np.pi/m
    az=np.ones(len(a))/m
    if not full:az[[0,-1]]*=.5
    r=np.sqrt(.5+.5*t)
    x=np.outer(r,np.sin(a));y=np.outer(r,np.cos(a))
    wt=np.outer(w*.5,az)
    return np.ascontiguousarray(np.vstack(([[0.,0.,0.]],np.column_stack((x.ravel(),y.ravel(),wt.ravel())),
                                          [[0.,1.,0.],[0.,-1.,0.],[1.,0.,0.]])),float)
def trace(x,i,s,n=8,m=16,e=0.,amin=0.,fixed=False,full=False):
    p=nodes(n,m,full)
    z=np.ascontiguousarray(x,float)
    g=np.ascontiguousarray(G[i] if np.shape(i)==(2,) else i,float)
    y=np.empty(len(p)*18+NC);info=np.zeros(26)
    assert g.shape==(2,3) and z.shape==(9,)

    status=kernel().d4_trace(z.ctypes.data,g.ctypes.data,p.ctypes.data,len(p),s,e,amin,y.ctypes.data,info.ctypes.data,int(fixed))
    if status!=1:raise ArithmeticError(status)
    assert np.isfinite(y).all()
    return y[:-NC],y[-NC:],info
def verify(tag='d4ready'):
    z,i,_=load('r3limit')
    zz=np.array(json.loads(Path('runs/d4expand_seed.json').read_text())['arms']['0']['variables'])
    results=[]
    for label,y in [('base',z),('expanding',zz)]:
        for s in (10,0,1,2,3,4,11):
            if label=='expanding'and s==10:
                try:trace(y,i,10)
                except ArithmeticError:continue
                raise RuntimeError('negative first propagation accepted')
            f,g,state=trace(y,i,s,16,32,fixed=True)
            r,v,b=measure(y,i,s,5,0.)
            score_old=(r/20.)**2
            delta=float(f@f-score_old)
            p,g,d=trace(y,i,s,16,32)
            u,g2,d2=trace(y,i,s,16,64,full=True)
            print(label,s,f@f,delta,p@p,min(g),state[20],flush=True)
            assert abs(delta)<1.e-8*max(1.,score_old) and abs(p@p-u@u)<1.e-9*max(1.,u@u)
            assert p@p<=f@f+1.e-11
            results.append(dict(key=label,slot=s,old=score_old,fixed=float(f@f),difference=delta,common=float(p@p),
                full=float(u@u),min_slack=float(min(g)),state=d.tolist()))
    Path('runs/'+tag+'_validation.json').write_text(json.dumps(results,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])

