"""The FP64 GPU version. Invoke only through gpuq + guard.py.
Before production, require unmodified d4 kernels and the new mode-zero path
to agree, and independently check the terminal bundles on CPU.
"""
import os
if os.environ.get('DEVICE_RMS')!='gpu':
    raise RuntimeError('Use the GPUQ wrapper with DEVICE_RMS=gpu')
from d5_chordcam import *
import d4_gpu as d4
from duty import pace
cp=d4.cp
cp.get_default_memory_pool().set_limit(size=960*1024**2)
def dev():
    return cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
def source5():
    return d4.source()+'\n'+Path('d5_secant.h').read_text()+'\n'+Path('d5_chordstep.h').read_text()
@lru_cache(None)
def module5():
    return cp.RawModule(code=source5(),options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
def launch(name,count,block,*a):
    pace(cp)
    f=module5().get_function(name)
    args=tuple(np.int32(x) if type(x)==int else (np.float64(x) if type(x)==float else x) for x in a)
    f(((count+block-1)//block,),(block,),args)
def fitgpu(X,I,S,n,m,steps,mu,damp,eps,mode,cap=2.,amin=.4,limit=.84,h=2.e-7):
    assert not np.any(S==4)
    if len(X)>640:
        out=[]
        for j in range(0,len(X),640):
            k=slice(j,j+640)
            out.append(fitgpu(X[k],I[k],S[k],n,m,steps,mu,damp,eps,mode,cap,amin,limit,h))
        return tuple(np.concatenate(a) for a in zip(*out))
    point=nodes(n,m);B,N=len(X),len(point);reps=8
    x=cp.asarray(np.ascontiguousarray(X,float))
    s=cp.asarray(S,dtype=cp.int32);L=cp.asarray(np.ascontiguousarray(G[I],float));p=cp.asarray(point)
    M=18*N+NC
    A=cp.zeros((B,32));Y=cp.empty((B,reps,M));W=cp.empty((B,reps,M-NC))
    U=cp.empty((B,M));H=cp.empty((B,reps,reps));status=cp.empty((B,reps),np.int32)
    short=cp.empty(B,np.int32);acc=cp.zeros(B,np.int32);d=cp.full(B,float(damp));T=cp.empty_like(x);z=cp.empty(B)
    prev=cp.empty((B,M));delta=cp.empty((B,M));direction=cp.empty((B,8));prod=cp.empty((B,10))
    pos=cp.zeros(B,np.int32);cnt=cp.zeros((B,8),np.int32)
    for j in range(steps):
        launch('eval4',B*reps,64,x,L,s,p,N,B,reps,eps,amin,h,Y,W,A,status)
        launch('normal4',B*96,96,Y,status,H,B,reps,M,h)
        launch('trial4',B,64,x,s,Y,status,H,T,d,B,reps,M,h,mu,limit,eps,1,0,0.)
        if mode:
            launch('bend5',B*128,128,Y,status,s,B,reps,M,prev,direction,pos,h,mode,delta)
            launch('contract5',B*10,64,Y,status,s,B,reps,M,pos,delta,h,mode,prod)
            launch('correct5',B,32,x,s,Y,status,H,T,d,B,reps,M,h,mu,limit,eps,direction,pos,delta,prod,mode,cap,cnt)
        launch('eval4',B,64,T,L,s,p,N,B,1,eps,amin,h,U,W,A,short)
        if mode:
            launch('keep5',B,64,x,T,s,Y,U,status,short,B,reps,M,mu,prev,direction,pos,cnt)
        launch('accept4',B,64,x,T,Y,U,d,acc,B,reps,M,mu)
    launch('eval4',B,64,x,L,s,p,N,B,1,eps,amin,h,U,W,A,short)
    launch('final4',B,64,x,U,A,z,acc,B,M,mu,steps,reps)
    X[:]=x.get()
    return z.get(),A.get(),cnt.get()
def validate(tag):
    x,i,s,k=samples(12,3217,sources)
    y=x.copy()
    rb,w=d4.solve(y,i,s,3,4,6,1.e-5,.4,1.4,.023,.84,freeF=1)
    Y=x.copy()
    r,a,c=fitgpu(Y,i,s,3,4,6,1.4,.023,1.e-5,0)
    err=np.max(abs(np.c_[Y-y,r-rb,a[:,26:31]-w[:,26:31]]),axis=0)
    print('baseline agreement',err,flush=True)
    assert err.max()<2.e-8
    tail=[]
    for mode in [1,2,3,4]:
        X=x.copy();Y=x.copy()
        r,a,c=fitgpu(Y,i,s,3,4,6,1.4,.023,1.e-5,mode)
        u,b,d=fitcpu(X,i,s,3,4,6,1.4,.023,1.e-5,mode)
        valid=(r<1.e8)&(u<1.e8)
        poly=[];end=[]
        for j in np.where(valid)[0]:
            ray,g,t=trace(Y[j],i[j],s[j],3,4,1.e-5,.4)
            poly.append([abs(ray@ray-a[j,26]),abs(min(g)-a[j,27])])
            end.append(abs(r[j]-u[j])/max(r[j],u[j]))
        q=np.max(poly,axis=0)
        du=np.quantile(end,[.5,.9,.99,1.])
        ct=c.sum(0).tolist()
        print('end',mode,q,du,ct,flush=True)
        assert q.max()<1.e-7 and du[0]<.001 and ct[5]>0
        tail.append(dict(mode=mode,raw_err=q.tolist(),cost_cpu_gpu=du.tolist(),count=ct,n=len(end)))
    data=dict(reference_kernel=hashlib.sha256(d4.source().encode()).hexdigest(),signature=hashlib.sha256(source5().encode()).hexdigest(),
      gpu=dev(),baseline=err.tolist(),terminal=tail,limit=cp.get_default_memory_pool().get_limit(),duty=os.getenv('RMS_DUTY'))
    Path('runs/'+tag+'_agreement.json').write_text(json.dumps(data,indent=1)+'\n')
    cp.get_default_memory_pool().free_all_blocks()
if __name__=='__main__':
    validate(sys.argv[1])
    batch(*sys.argv[1:])

