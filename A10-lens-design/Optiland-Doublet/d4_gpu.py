"""Aimed 3D doublet solver on CUDA with the same FP64 physics as d4_native.

One ray bundle per thread in grids with many designs. Derivatives share the
real image plane elimination but no small-angle approximation. Unlike CPU
early termination, an iteration evaluates all proposed steps even on failure.
"""
from d4_opt import *
from duty import pace
import cupy as cp
import re,os
from hashlib import sha256

def source():
    orig=Path('d4_native.cpp').read_text()
    head=orig[orig.index('constexpr int NC'):orig.index('extern "C" int d4_trace')]
    head=head.replace('inline ','__device__ __forceinline__ ')
    head=head.replace('bool init(','__device__ bool init(').replace('bool aim(','__device__ bool aim(')
    head=head.replace('for(int k:{1,0,2}){','for(int _a=0;_a<3;_a++){int k=_a==2?2:1-_a;')
    head=head.replace('int trace(','__device__ int trace(')
    head=head.replace('std::hypot','hypot').replace('std::fill_n(g,NC,1.);','for(int i=0;i<NC;i++)g[i]=1.;')
    head=head.replace('abs(','fabs(')
    init=head[head.index('__device__ bool init'):head.index('// Aim at')]
    diagn=init.replace('__device__ bool init','__device__ int init')
    for i in range(init.count('return false;')):
        diagn=diagn.replace('return false;','return -'+str(11+i)+';',1)
    head=head.replace(init,diagn).replace('if(!l.init(z,G,slot))return -1;',
       'int code=l.init(z,G,slot); if(code<1){if(info){for(int j=0;j<9;j++)info[j]=z[j];for(int j=0;j<6;j++)info[9+j]=G[j];for(int j=0;j<3;j++){info[15+j]=l.c[j];info[18+j]=l.d[j];}info[21]=slot;}return code;}')
    # The same KKT subproblem, damped to stay within the normalized trust region.
    qp=orig[orig.index('constexpr int NZ='):orig.index('struct Buffer')]
    qp=qp.replace('inline ','__device__ __forceinline__ ').replace('constexpr double weight','__device__ __constant__ double weight').replace('copy_n(t,p,d);','for(int i=0;i<p;i++)d[i]=t[i];')
    return head+qp.replace('abs(','fabs(')+Path('d4_solver.cu').read_text().replace('abs(','fabs(')

@lru_cache(None)
def module():
    return cp.RawModule(code=source(),options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))

def launch(name,count,block,*a):
    pace(cp)
    f=module().get_function(name)
    args=tuple(np.int32(x) if type(x)==int else (np.float64(x) if type(x)==float else x) for x in a)
    f(((count+block-1)//block,),(block,),args)


def solve(X,I,S,n,m,steps,eps=1.e-5,amin=.47,mu=1.,damp=.02,limit=.78,
          freeF=1,frontBound=0,cmax=0.,h=2.e-7,ret=False):
    point=nodes(n,m)
    B,N=len(X),len(point)
    assert B and np.shape(X)==(B,9)
    assert not (frontBound and np.any(S==10))
    x=cp.asarray(np.ascontiguousarray(X,float))
    s=cp.asarray(S,dtype=cp.int32);L=cp.asarray(np.ascontiguousarray(G[I],float))
    p=cp.asarray(point)
    reps=7+int(np.any(S==4))+freeF
    M=18*N+NC
    A=cp.zeros((B,32))
    Y=cp.empty((B,reps,M));W=cp.empty((B,reps,M-NC))
    U=cp.empty((B,M));H=cp.empty((B,reps,reps))
    status=cp.empty((B,reps),np.int32)
    short=cp.empty(B,np.int32);acc=cp.zeros(B,np.int32)
    d=cp.full(B,float(damp));T=cp.empty_like(x);z=cp.empty(B)

    for j in range(steps):
        launch('eval4',B*reps,64,x,L,s,p,N,B,reps,eps,amin,h,Y,W,A,status)
        launch('normal4',B*96,96,Y,status,H,B,reps,M,h)
        launch('trial4',B,64,x,s,Y,status,H,T,d,B,reps,M,h,mu,limit,eps,freeF,frontBound,cmax)
        launch('eval4',B,64,T,L,s,p,N,B,1,eps,amin,h,U,W,A,short)
        launch('accept4',B,64,x,T,Y,U,d,acc,B,reps,M,mu)
    launch('eval4',B,64,x,L,s,p,N,B,1,eps,amin,h,U,W,A,short)
    launch('final4',B,64,x,U,A,z,acc,B,M,mu,steps,reps)
    X[:]=x.get()
    rr=z.get();v=A.get()
    if ret:return rr,v,U.get(),short.get()
    return rr,v
def trial(dst='d4GPU'):
    t=time.monotonic()
    a=np.load('models/d4TX0.npz')
    idx=np.arange(0,len(a['z']),7)
    y=a['z'][idx];i=a['I'][idx]
    z,j,s=load('r3limit')
    I=np.vstack([np.tile(j,(7,1)),i]);X=np.vstack([np.tile(z,(7,1)),y])
    S=np.resize([10,0,1,2,3,4,11],len(X)).astype(np.int32)
    assert np.max(X[:,8])<1.01
    n,m=4,5
    eps,amin=1.e-5,.47
    Y=X.copy()
    a,b,V,status=solve(Y,I,S,n,m,0,eps,amin,ret=True)
    print('device',cp.cuda.runtime.getDeviceProperties(0)['name'],len(I),float(time.monotonic()-t))
    print('status',status[:14],np.unique(status,return_counts=True),b[:7,26:28].round(8))
    print('first',b[0,:25])
    checks=[];reject=0
    for k,(x,g,q)in enumerate(zip(X,I,S)):
        try:u,r,c=trace(x,g,int(q),n,m,eps,amin)
        except ArithmeticError:
            assert status[k]<0
            reject+=1
            continue
        assert status[k]>0,(k,status[k],q,x,g)
        checks.append([np.max(abs(np.r_[u,r]-V[k])),np.max(abs(c-b[k,:26])),abs(u@u-b[k,26])])
    err=np.max(checks,axis=0)
    print('comparison',err,len(checks),reject,flush=True)
    assert np.all(err<2.e-9)

    t=time.monotonic()
    Y=X.copy()
    b,c=solve(Y,I,S,n,m,19,eps,amin,mu=1.45)
    timing=time.monotonic()-t
    actual=[];pred=[]
    for k in np.flatnonzero(b<1.e9):
        u,r,model=trace(Y[k],I[k],int(S[k]),n,m,eps,amin)
        actual.append([abs(u@u-c[k,26]),abs(min(r)-c[k,27])])
        if a[k]<1.e9:pred.append(float(c[k,28]))
    assert np.max(actual)<2.e-9 and np.mean(pred)>3
    doc=dict(device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),kernel=sha256(source().encode()).hexdigest(),
          max_error=err.tolist(),accepted=len(checks),refused=reject,after=np.max(actual,axis=0).tolist(),
          iterations=19,nfev_per_shape=int(c[0,30]),min_trial=float(min(b)),elapsed=timing,
          mean_accepted=float(np.mean(pred)),duty=os.getenv('RMS_DUTY'),precision='FP64')
    print(doc,flush=True)
    P.joinpath(dst+'_agreement.json').write_text(json.dumps(doc,indent=1)+'\n')
if __name__=='__main__':trial(*sys.argv[1:])

