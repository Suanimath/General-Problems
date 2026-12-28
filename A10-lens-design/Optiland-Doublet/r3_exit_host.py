"""Small scalar regression for interval covers when the GPU is occupied.
Compile the same geometry using nextafter expansion on host binary64.
Independent high-precision meridional checks are in r3_exit_check.py.
"""
from r3_focal import *
import ctypes as ct
import tempfile,subprocess
from functools import lru_cache

def compile_host(source,dest,extra=''):
    defs=['#include <cmath>','#include <algorithm>','using namespace std;',
          '#define __device__','#define __forceinline__ inline','#define __global__',
          'struct Dim{int x;}; thread_local Dim blockIdx,blockDim={1},threadIdx;']
    for fun,symbol in [('add','+'),('sub','-'),('mul','*'),('div','/'),('sqrt','sqrt')]:
        args='double a,double b' if fun!='sqrt' else 'double a'
        op='a'+symbol+'b' if fun!='sqrt' else 'sqrt(a)'
        for side,sgn in [('rd','-'),('ru','')]:
            defs.append(f'inline double __d{fun}_{side}({args}){{return nextafter({op},{sgn}INFINITY);}}')
    cpp='\n'.join(defs+[source,extra])
    subprocess.run(['g++','-x','c++','-O3','-fPIC','-fno-fast-math','-ffp-contract=off',
                    '-std=c++17','-shared','-o',str(dest),'-'],input=cpp.encode(),check=True)


def compile_opt():
    src=Path("r3_box.cu").read_text().split("extern ")[0]+"\n"+Path("r3_exit.cu").read_text()
    extra=r'''
extern "C" void cpu(const double*shape,const double*glass,const int*pairs,int N,
        const double*ang,const double*rad,double*box,int*code,int first,int cuts,int level){
  for(int j=0;j<N;j++){blockIdx.x=j; cover(shape,glass,pairs,N,ang,rad,box,code,first,cuts,level);}
}'''
    with tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp)/'cap.so'
        compile_host(src,f,extra)
        lib=ct.CDLL(str(f))
    fun=lib.cpu
    fun.argtypes=[ct.c_void_p]*3+[ct.c_int]+[ct.c_void_p]*4+[ct.c_int]*3
    fun.restype=None
    return fun


def invoke(fun,shape,P,rad,ang,x=None,cuts=5,level=6):
    N=len(P);out=np.zeros((N,3,2))if x is None else np.ascontiguousarray(x.copy())
    code=np.full(N,-1,dtype=np.int32)
    assert P.dtype==np.int32 and all(v.flags.c_contiguous for v in (shape,G,P,ang,rad,out,code))
    vars=[a.ctypes.data for a in (shape,G,P,ang,rad,out,code)]
    fun(*vars[:3],N,*vars[3:],int(x is None),cuts,level)
    assert np.min(code)>=0,(np.unique(code,return_counts=True),P[code<0][:5])
    return code,out


def run(stride=997,depth=10):
    start=time.monotonic()
    p=catalog();k=len(p)//2
    x=arrays();nodes,rad,ang=pupil()
    idx=np.flatnonzero((G[p[:k]]==G[load('r3focus')[1]]).all(axis=(1,2)))
    assert len(idx)==1
    ref=int(idx[0]);ids=np.union1d(np.arange(0,k,stride),ref)
    fun=compile_opt()
    rows=[];prior=None
    for j in range(depth+1):
        if j:
            width=Q[:,:,1]-Q[:,:,0]
            sel=(width[:,1]>.08*width[:,0]/.0002).astype(int)
            y=Q[np.arange(len(Q)),sel]
            q=y[:,0]+.5*(y[:,1]-y[:,0])
            a=Q.copy();b=Q.copy()
            a[np.arange(len(Q)),sel,1]=b[np.arange(len(Q)),sel,0]=q
            ids=np.tile(ids,2);prior=np.vstack((a,b))
        code,out=invoke(fun,x,p[ids],rad,ang,prior,5 if j==0 else 2,6)
        ids=ids[code==0];Q=out[code==0]
        assert ref in ids
        rows.append(dict(depth=j,kept=len(ids),groups=len(np.unique(ids)),
                 hist=np.bincount(code).tolist(),known=Q[ids==ref][:1].tolist()))
        print(j,len(ids),len(np.unique(ids)),np.bincount(code),np.median(Q[:,:,1]-Q[:,:,0],axis=0),
            'sec',round(time.monotonic()-start,1))
        if len(ids)>100000:break
    Path('runs/r3exit_cpu.json').write_text(json.dumps(dict(stride=stride,depth=depth,log=rows),indent=2)+'\n')


if __name__=='__main__':run(*map(int,sys.argv[1:]))

