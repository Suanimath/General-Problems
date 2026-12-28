"""Direct FP64 15-face Snell and complex OTF stress recheck on CUDA.

One shared-lock invocation is short, interleaved with event-timed idle
periods. Profiles never replace the official evaluator's scores.
"""
import cupy as cp
import numpy as np
from pathlib import Path
import time,os,sys,hashlib

def run(key,dst,N='256',first='0',last='100000',batch='2'):
    started=time.perf_counter()
    assert key.startswith('x4')and dst.startswith('x4')
    assert os.environ['DEVICE_RMS']=='gpu' and os.environ['NVIDIA_TF32_OVERRIDE']=='0'
    duty=float(os.environ['RMS_DUTY']);assert 0.<duty<=.15
    NN=int(N);batch=int(batch);first=int(first);last=int(last)
    assert NN in (256,512) and 1<=batch<=(4 if NN==256 else 1)
    path=Path('runs/'+dst+'_cuda.npz')
    assert not path.exists()
    p=np.load('models/'+key+'.npz')
    group=p['names'];sign=p['sha256'];N0=(NN==512)*1
    for name,sha in zip(group,sign):
        assert hashlib.sha256(Path('models/'+name+'.optiland.json').read_bytes()).hexdigest()==sha
    F,H,idx,mask=(p[k]for k in ('face','para','index','geometry_pass'))
    ref=p['nominal_mtf'][:,N0];score=p['nominal_scores'][:,N0]
    assert F.dtype==np.float64 and H.dtype==np.float64 and F.shape[1:]==(15,9)
    assert H.shape==(len(F),4) and F.flags.c_contiguous
    last=min(last,len(idx));assert 0<=first<last
    # Reuse local, independently developed complex OTF and tangent routines.
    prefix=Path('wide.cu').read_text().split('extern "C"')[0]
    wav=Path('screen.cu').read_text()
    suffix=wav[wav.index('extern "C" __global__ void wavefront'):]
    code=prefix+Path('x4stressgpu.cu').read_text()+'\n'+suffix
    kernel=cp.RawModule(code=code,options=('--std=c++17',))
    trace,wave,correlate=[kernel.get_function(k)for k in ('actual15','wavefront','overlap')]
    device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
    print('device',device,key,NN,first,last,'aim',duty,'batch',batch,flush=True)
    tp=cp.cuda.Event();tq=cp.cuda.Event()
    def invoke(fn,j,*args):fn(((j+127)//128,),(128,),args)
    active=0.;all_m=[];flags=[];top=first;maxerr=0.
    tick=time.perf_counter()
    def checkpoint(end_point):
        V=np.concatenate(all_m);fail=np.concatenate(flags)
        S=np.mean((1.-V)**2,axis=(1,2))
        passes=mask[first:top]&(fail==0)&np.isfinite(S)
        elapsed=time.perf_counter()-tick
        assert active<=elapsed*(duty+.0001)
        tmp=path.with_suffix('.part.npz')
        np.savez_compressed(tmp,source=key,device=device,N=NN,precision='FP64',target_duty=duty,
            active_seconds=active,seconds=elapsed,first=first,end=top,requested_end=last,index=idx[first:top],
            M=V,score=S,nominal_max_diff=maxerr,geometry_pass=mask[first:top],flag=fail,passes=passes,
            sha256=sign,names=group,kernel_sha256=hashlib.sha256(code.encode()).hexdigest())
        tmp.replace(path)
        print('finished'if end_point else 'checkpoint',dst,first,top,last,int(np.sum(passes)),
              maxerr,round(active,5),round(elapsed,4),flush=True)
    last_save=tick
    for start in range(first,last,batch):
        if time.perf_counter()-started>38. and start>first:break
        end=min(start+batch,last);B=end-start
        n=np.int32(NN);b=np.int32(B)
        tp.record()
        f=cp.asarray(F[start:end]);h=cp.asarray(H[start:end])
        X=cp.ascontiguousarray(h[:,3])
        rays=cp.zeros((B,12,NN*NN+5,6),dtype=cp.float64)
        z=cp.zeros((B,12,NN*NN,2),dtype=cp.float64)
        out=cp.zeros((B,4,3,2,2),dtype=cp.float64)
        bad=cp.zeros(B,dtype=cp.int32)
        invoke(trace,B*12*(NN*NN+5),f,h,b,n,rays,bad)
        invoke(wave,B*12*NN*NN,rays,X,b,n,z)
        invoke(correlate,B*24*128,rays,z,b,n,out)
        m=cp.linalg.norm(cp.mean(out,axis=2),axis=-1).get()
        fail=bad.get()
        tq.record();tq.synchronize()
        dt=.001*cp.cuda.get_elapsed_time(tp,tq)
        active+=dt
        time.sleep(dt*(1.-duty)/duty)
        for k,(i,e)in enumerate(idx[start:end]):
            if e<0:
                diff=np.max(abs(m[k]-ref[i]))
                value=np.mean((1.-m[k])**2)
                print('nominal',group[i],NN,int(fail[k]),value,score[i],diff,flush=True)
                assert fail[k]==0 and diff<1.e-8 and abs(value-score[i])<1.e-9
                maxerr=max(maxerr,diff)
        flags.append(fail);all_m.append(m);top=end
        del rays,z,out,bad
        if time.perf_counter()-last_save>6. and top<last:
            checkpoint(False);last_save=time.perf_counter()
    checkpoint(True)
if __name__=='__main__':run(*sys.argv[1:])

