"""Shared GPU FP64-only bounded batches for local three-catalogue screening.
Start with CPU x4ternary.py prepare. Inspect the completed per-slot files,
then resume here as needed, and end with CPU x4ternary.py finish.
This worker requires the project's GPU thermal supervisor and duty limit.
"""
import sys,time,os,json,itertools
from pathlib import Path
import numpy as np
import cupy as cp

kernel=r'''
extern "C" __global__ void scan(
 const int N, const int i0, const int len, const double threshold,
 const double *__restrict__ ab, const double *__restrict__ ac,
 const double *__restrict__ bc, const double *__restrict__ ga,
 const double *__restrict__ gb, const double *__restrict__ gc,
 const double *__restrict__ side, const double *__restrict__ v,
 const double *__restrict__ gram, unsigned int *__restrict__ output,
 unsigned int *count, const unsigned int capacity){
 for(unsigned int p=blockDim.x*blockIdx.x+threadIdx.x;p<len;p+=blockDim.x*gridDim.x){
    const int ij=(int)p/N;
    const int k=(int)p-N*ij;
    const int i=ij/N+i0, j=ij%N;
    double f=ab[i*N+j]+ac[i*N+k]+bc[j*N+k];
    if(f<=threshold){
       double z[NY]={0.};
       #pragma unroll
       for(int sweep=0;sweep<NS;sweep++){
         #pragma unroll
         for(int r=0;r<NY;r++){
            if(f>threshold)continue;
            double q=side[r]+ga[r*N+i]+gb[r*N+j]+gc[r*N+k];
            #pragma unroll
            for(int t=0;t<NY;t++)q+=z[t]*gram[r*NY+t];
            double d=fmax(-v[r]-z[r],-q);
            f-=d*(q+0.5*d);
            z[r]+=d;
         }
       }
       if(f<=threshold){
          unsigned int rank=atomicAdd(count,1U);
          if(rank<capacity)output[rank]=p+(unsigned int)i0*N*N;
       }
    }
 }
}'''

def run(key,first='0',last='35',limit='12',sweeps='1',step='60'):
    start=time.perf_counter()
    assert key.startswith('x4') and os.environ['DEVICE_RMS']=='gpu'
    duty=float(os.environ['RMS_DUTY'])
    assert 0.<duty<=.15 and os.environ['NVIDIA_TF32_OVERRIDE']=='0'
    limit,sweeps,step=map(int,(limit,sweeps,step))
    assert 1<=limit<=22 and 1<=sweeps<=3 and 1<=step<=160
    model=np.load('models/'+key+'.npz')
    n=model['W'].shape[1]
    assert n**3<2**32 and step*n*n<2**31
    threshold=float(model['threshold']);C=float(model['C'])
    pairs=model['pairs']
    device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
    print('device',device,'pupil-model',key,n,'limit',limit,'sweeps',sweeps,flush=True)
    scan=cp.RawKernel('#define NY '+str(limit)+'\n#define NS '+str(sweeps)+'\n'+kernel,'scan',options=('--std=c++11',))
    scan.compile()
    dt=time.perf_counter()
    W,Z,Q,G=[cp.asarray(model[k],dtype=cp.float64) for k in('W','Z','Q','grad')]
    v=cp.asarray(model['v'][:limit]);side=cp.asarray(model['side'][:limit])
    gram=cp.asarray(np.ascontiguousarray(model['gram'][:limit,:limit]))
    assert min(len(v),len(side),len(gram))==limit
    assert all(x.dtype==cp.float64 for x in (W,Z,Q,G,v,side,gram))
    capacity=375000
    dIds=cp.empty(capacity,dtype=cp.uint32);count=cp.zeros(1,dtype=cp.uint32)
    cp.cuda.Stream.null.synchronize()
    elapsed=time.perf_counter()-dt
    # Do not charge library/driver initialization as active device time.
    # Allow an idle interval after transfers, matrix construction and scans.
    idle=(1.-duty)/duty
    time.sleep(idle*min(.04,elapsed))
    maxtime=45.
    events=[];total_size=0
    for it,(i,j,k)in enumerate(pairs[int(first):int(last)],start=int(first)):
        path=Path('runs/'+key+'_g'+str(it)+'.npz')
        if path.exists():continue
        if time.perf_counter()-start>=maxtime:break
        t0=time.perf_counter();t1=cp.cuda.Event();t2=cp.cuda.Event();t1.record()
        ab=C+W[i,:,None]+W[j,None,:]+(Z[i]@Q[i,j])@Z[j].T
        ac=W[k,None,:]+(Z[i]@Q[i,k])@Z[k].T
        bc=(Z[j]@Q[j,k])@Z[k].T
        t2.record();t2.synchronize()
        active=cp.cuda.get_elapsed_time(t1,t2)*.001
        time.sleep(active*idle)
        blocks=[];chunk=step;f=0
        while f<n:
            last0=min(f+chunk,n)
            length=(last0-f)*n*n
            t1.record()
            count.fill(0)
            scan((min((length+255)//256,24576),),(256,),(
              np.int32(n),np.int32(f),np.int32(length),np.float64(threshold+1.e-13),
              ab,ac,bc,G[i],G[j],G[k],side,v,gram,dIds,count,np.uint32(capacity)))
            number=int(count.get()[0])
            if number<=capacity:
                if number:blocks.append(dIds[:number].get())
                f=last0
            else:
                assert chunk>=2,('increase multiplier rows',it,number)
                chunk=max(1,chunk//2)
            t2.record();t2.synchronize()
            t=cp.cuda.get_elapsed_time(t1,t2)*.001
            time.sleep(t*idle);active+=t
            if time.perf_counter()-start>=maxtime+1. and f<n:break
        if f<n:break
        out=np.concatenate(blocks)if blocks else np.array([],np.uint32)
        total_size+=out.nbytes
        assert total_size<15000000,('unexpected survivor count',len(out),it)
        np.savez_compressed(path,n=n,slots=[i,j,k],threshold=threshold,ids=out,limit=limit,
            sweeps=sweeps,active_seconds=active,guard_duty=duty,device=device,precision='FP64')
        elapsed=time.perf_counter()-t0
        events.append([it,len(out),active,elapsed])
        print('swept',it,n**3,len(out),round(active,4),round(elapsed,3),round(time.perf_counter()-start,2),flush=True)
    print('done',len(events),sum(x[2]for x in events),time.perf_counter()-start,flush=True)

if __name__=='__main__':run(*sys.argv[1:])
