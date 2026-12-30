"""d transfer with Petzval, chromatic and real aperture residuals."""
from pathlib import Path
import argparse
import r6lag as L
import r6relay as R
from r6gpu_search import Batch,kernel,empty,down
from o6host import cp,pulse
from o6lock import family,rank,cli,launch,HEADER
def plan(opt,base,g,use,a):
    mod=R.get('\n'.join(('#undef D',Path('../../o6disp.cuh').read_text(),
          Path('../../o6reflow.cuh').read_text(),Path('../../o6lock.cuh').read_text(),
          Path('../../o6lockgen.cuh').read_text(),'#define D __device__ __forceinline__',
          Path('r6reflow.cu').read_text(),Path('r6lock.cu').read_text())))
    org=Batch(opt,5,1,(12,24,128),1.e6,2.e-7)
    s,val=org.physical(base)
    tmp=empty(5,24);rays=empty(24,4);bad=cp.zeros(1,cp.int32)
    ids=cp.empty(len(g),cp.int32);num=cp.zeros(1,cp.int32)
    kernel(mod,'flIndex',1,(len(g),use,ids,num),threads=32)
    kernel(mod,'rfStart',1,(s,tmp,rays,bad),threads=32)
    q=cp.zeros(512);test=empty(12)
    launch(mod,'rlStart',1,32,s,base,rays,q,test,bad)
    pulse(force=True)
    check,pool=family(mod,q,g,use,bad,3)
    n=num.item()
    doc=dict(reference=down(s),check=check,sensor_diff_mm=down(test),active_spectra=n,
             fields=(HEADER+' f_error pilot_um2 penalty refocus A B left right sampler mode').split(),groups=[])
    N=a.samples
    rows=empty(2,N,28);starts=[]
    for mode in a.charts:
        counter=cp.zeros((2,10),cp.int32)
        common=(q,g,pool,ids,n,mode,a.seed,a.stretch)
        for off in range(0,N,a.chunk):
            size=min(a.chunk,N-off)
            launch(mod,'rlDraw',((size+63)//64,2),64,s,rays,*common,a.it,a.blend,N,off,size,rows,counter)
            pulse()
        note,count,pick=rank(mod,mode,rows,N,a.top,counter)
        doc['groups'].append(note)
        if not count:continue
        values=empty(2*count,64);subset=empty(2*count,28)
        launch(mod,'rlSave',1,128,s,base,*common,N,count,rows,pick,values,subset,bad)
        pulse()
        if bad.item() or not cp.all(cp.isfinite(values)).item():raise ArithmeticError('replay')
        note['selected']=down(subset)
        starts.append(values)
    if not starts or sum(len(x) for x in starts)<2*a.keep:
        L.save(a.out,dict(params=vars(a),variation=doc))
        raise ArithmeticError('too few candidates')
    return cp.concatenate(starts,axis=0),doc
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--keep',type=int,default=4)
    p.add_argument('--steps',type=int,default=51)
    p.add_argument('--polish',type=int,default=68)
    p.add_argument('--dry',action='store_true')
    p.add_argument('--rule',nargs=3,type=int,default=[5,5,9])
    a=cli(p);a.radau=True
    if Path(a.out).exists():raise FileExistsError(a.out)
    L.run(a,plan,('spectral','finite'))
