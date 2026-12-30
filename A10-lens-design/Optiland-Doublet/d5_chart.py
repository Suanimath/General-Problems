"""Cross-check C++ host and CUDA implementations of the quartic chart."""
from d5_map import *
from functools import lru_cache
import ctypes as ct
import os,subprocess,hashlib,time
from duty import pace
@lru_cache(None)
def kernel():
    src=Path('d5_quartic.h')
    key=hashlib.sha256(src.read_bytes()).hexdigest()[:15]
    p=Path('runs/d5_'+key+'.so')
    if not p.exists():
        subprocess.run(['g++','-std=c++17','-fno-fast-math','-ffp-contract=off','-O3','-march=native','-x','c++','-fPIC','-shared',str(src),'-o',str(p)],check=True)
    f=ct.CDLL(str(p)).d5_test;f.restype=None
    f.argtypes=[ct.c_void_p,ct.c_int,ct.c_double,ct.c_void_p,ct.c_void_p]
    return f
@lru_cache(None)
def gpu_kernel():
    import cupy as cp
    return cp.RawKernel(Path('d5_quartic.h').read_text(),'d5_test',options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))

def invert(X,limit=16.,device='cpu'):
    if device=='cpu':
        X=np.ascontiguousarray(X,float)
        r=np.zeros((len(X),4,8))
        counts=np.zeros(len(X),np.int32)
        kernel()(X.ctypes.data,len(X),limit,r.ctypes.data,counts.ctypes.data)
    else:
        import cupy as cp
        r=cp.zeros((len(X),4,8))
        counts=cp.zeros(len(X),cp.int32)
        X=cp.ascontiguousarray(cp.asarray(X,dtype=cp.float64))
        pace(cp)
        gpu_kernel()(((len(X)+127)//128,),(128,),(X,np.int32(len(X)),np.float64(limit),r,counts))
    return r,counts

def test(device='cpu',tag='d5_chart'):
    records=json.load(open('runs/d5_map.json'))['fixtures']
    par=[];actual=[];ex=[]
    for row in records:
        l,i,s=load(row['key'])
        a=encode(l,i)
        par.append([*a[:5],*row['target']]);actual.append(a[5:])
        ex.append(sum(abs(w[0])<16 for w in row['roots']))
    X=np.array(par)
    r,k=invert(X)
    report=dict(num=len(X),root_checked=int(sum(ex)),count_errors=int(np.sum(np.array(ex)!=k)))
    if device=='gpu':
        import cupy as cp
        y,j=invert(X,device=device);y=y.get();j=j.get()
        report.update(hardware=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),gpu_counts=int((k!=j).sum()),gpu_worst=float(np.max(abs(r-y))))
        r,k=y,j
    e=np.linalg.norm(r[:,:,:4]-np.array(actual)[:,None],axis=2)
    e[np.arange(4)>=k[:,None]]=1.e10
    a=e.min(1)
    report.update(max_error=float(max(a)),matches=int(np.sum(a<1.e-7)),worst=records[np.argmax(a)]['key'],source=hashlib.sha256(Path('d5_quartic.h').read_bytes()).hexdigest())
    print(report,flush=True)
    Path('runs/'+tag+'_'+device+'.json').write_text(json.dumps(report,indent=1)+'\n')
    assert max(a)<1.e-7 and not report['count_errors']
if __name__=='__main__':test(*sys.argv[1:])
