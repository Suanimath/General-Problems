"""Matched pupil, field and dispersion continuation from alternate stops."""
from d5_allstop import *
import json,time
def gpu_test(tag='d5_sgpu'):
    import cupy as cp
    a=np.load('models/d5_sphAFit.npz')
    ids=np.arange(0,len(a['z']),21)
    i=a['I'][ids];s=a['s'][ids]
    x=a['z'][ids].copy()
    d=[]
    for E,beta in [(0.,1.),(.54,1.25),(1.,1.)]:
        H=x.copy();K=x.copy()
        r,y=fit(H,i,s,E,beta,3,5,0,on_gpu=False)
        p,b=fit(K,i,s,E,beta,3,5,0,on_gpu=True)
        w=(r<1.e8)&(p<1.e8)
        loss=float(np.max(abs(y[w,26]-b[w,26])/np.maximum(.001,y[w,26])))
        rec=dict(fraction=E,beta=beta,valid=int(w.sum()),total=len(w),unmatched=int(np.count_nonzero((p<1.e8)!=(r<1.e8))),
             discrepancy=loss)
        d.append(rec)
        print(rec,flush=True)
        assert loss<1.e-5
    Path('runs/'+tag+'.json').write_text(json.dumps(dict(device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),trials=d),indent=1)+'\n')
if __name__=='__main__':gpu_test(*sys.argv[1:])

