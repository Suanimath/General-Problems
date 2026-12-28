"""GPU FP64 exhaustive width^5 surrogate minimization, one shared-lock batch."""
import time,os,sys,itertools
from pathlib import Path
import numpy as np
import cupy as cp

code=r'''
extern "C" __global__ void reduce_pair(
 const int n, const int first, const double C,
 const double *__restrict__ s, const double *__restrict__ h,
 double *__restrict__ out, int *__restrict__ index){
   const int l=threadIdx.x, p=first+blockIdx.x, n2=n*n;
   const int a=p/n2, b=(p/n)%n, c=p%n;
   __shared__ double u[144],v[144];
   __shared__ double value[128];
   __shared__ int loc[128];
   const double* bc=h+4*n2;
   for(int x=l;x<n;x+=128){
     u[x]=s[3*n+x]+h[2*n2+a*n+x]+h[5*n2+b*n+x]+h[7*n2+c*n+x];
     v[x]=s[4*n+x]+h[3*n2+a*n+x]+h[6*n2+b*n+x]+h[8*n2+c*n+x];
   }
   __syncthreads();
   double best=1e99; int k=0;
   for(int e=l;e<n;e+=128){
      double ve=v[e];
      for(int d=0;d<n;d++){
         double t=u[d]+ve+h[9*n2+d*n+e];
         if(t<best){best=t;k=d*n+e;}
      }
   }
   value[l]=best;loc[l]=k;
   __syncthreads();
   for(int z=64;z>=1;z/=2){
       if(l<z&&value[l+z]<value[l]){
            value[l]=value[l+z];loc[l]=loc[l+z];
       }
       __syncthreads();
   }
   if(!l){
      double f=C+s[a]+s[n+b]+s[2*n+c]+h[a*n+b]+h[n2+a*n+c]+bc[b*n+c];
      out[p]=f+value[0];index[p]=loc[0];
   }
}'''
def run(key,first='0',last='6',keep='3000',batch='12500'):
    start=time.perf_counter()
    assert key.startswith('x4')and os.environ['DEVICE_RMS']=='gpu'
    duty=float(os.environ['RMS_DUTY'])
    assert 0.<duty<=.15 and os.environ['NVIDIA_TF32_OVERRIDE']=='0'
    idle=(1.-duty)/duty
    model=np.load('models/'+key+'.npz')
    device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
    n=model['scores'].shape[-1]
    assert 8<=n<=144
    count=min(n**3,int(keep));batch=min(20000,int(batch))
    print('setup',device,key,n,count,batch,duty,flush=True)
    fn=cp.RawKernel(code,'reduce_pair',options=('--std=c++11',));fn.compile()
    s=cp.asarray(model['scores']);x=cp.asarray(model['vectors']);H=cp.asarray(model['cross'])
    assert s.dtype==x.dtype==H.dtype==cp.float64
    off=model['offset']
    y=cp.empty(n**3,cp.float64);I=cp.empty(n**3,cp.int32)
    a,b=cp.cuda.Event(),cp.cuda.Event()
    stopped=False
    for j in range(int(first),min(len(off),int(last))):
        path=Path('runs/'+key+'_m'+str(j)+'.npz')
        if path.exists():continue
        if time.perf_counter()-start>42.:break
        tick=time.perf_counter();a.record()
        pairs=cp.stack([x[k]@H[j,r]@x[l].T for r,(k,l)in enumerate(itertools.combinations(range(5),2))])
        b.record();b.synchronize();active=cp.cuda.get_elapsed_time(a,b)*.001
        time.sleep(active*idle)
        for f in range(0,n**3,batch):
            a.record();length=min(n**3-f,batch)
            fn((length,),(128,),(np.int32(n),np.int32(f),np.float64(off[j]),s[j],pairs,y,I))
            b.record();b.synchronize()
            dt=cp.cuda.get_elapsed_time(a,b)*.001;active+=dt
            time.sleep(dt*idle)
            if time.perf_counter()-start>46.:stopped=True;break
        if stopped:break
        a.record()
        pick=cp.argsort(y)[:count]
        value=y[pick].get()
        idx=I[pick].get()
        p=pick.get()
        b.record();b.synchronize()
        dt=cp.cuda.get_elapsed_time(a,b)*.001;active+=dt
        time.sleep(dt*idle)
        choices=np.column_stack([p//(n*n),(p//n)%n,p%n,idx//n,idx%n]).astype(np.int16)
        assert np.isfinite(value).all()and np.min(choices)>=0 and np.max(choices)<n
        elapsed=time.perf_counter()-tick
        np.savez_compressed(path,slots=model['order'],n=n,profile=j,value=value,choices=choices,device=device,
          precision='FP64',target_duty=duty,seconds=elapsed,active_seconds=active)
        print('minimum',key,j,n**5,value[0],choices[0],round(active,4),round(elapsed,3),
           round(time.perf_counter()-start,3),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
