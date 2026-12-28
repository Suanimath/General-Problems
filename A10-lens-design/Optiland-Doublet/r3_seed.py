"""GPU split generator. A separate real-ray solve is required after this screen."""
from r2_extended import extend
extend()
import json,sys,time
from pathlib import Path
import numpy as np
from base import G,grid,load,measure,names,V
from gpu import cp,optimize
from duty import pace
from project import allpairs

mod=cp.RawModule(code=Path('model.cpp').read_text()+'\n'+Path('r3_split.cu').read_text(),options=('--std=c++17','--fmad=false'))
nodes=cp.asarray(grid(12)[0][1:7].copy())
table=cp.asarray(G)


def kernel(pair,par,style,explicit=False):
    pace(cp)
    L=len(pair)
    out=cp.empty((L*2,16),dtype=cp.float64)
    code=cp.empty(L*2,dtype=cp.int32)
    assert pair.flags.c_contiguous and pair.dtype==cp.int32
    assert par.flags.c_contiguous and par.dtype==cp.float64
    mod.get_function('split3')(((L+127)//128,),(128,),
        (table,pair,par,nodes,np.int32(L),np.int32(explicit),np.int32(style),out,code))
    return out,code


def check():
    t=json.loads(Path('runs/r3split_check.json').read_text())
    pa,ix,x0=[],[],[]
    for row in t['cases']:
        z,i,s=load(row['key'])
        if s!=10:continue
        factor=100.99995/(100.+z[8])
        z[:3]/=factor
        z[3:6]*=factor
        x0.append(z)
        pa.append(row['parameters']);ix.append(i)
    q,s=kernel(cp.asarray(ix,dtype=cp.int32),cp.asarray(pa),0,True)
    hit=cp.flatnonzero(s>=0).get()
    assert len(hit)==len(x0)
    assert np.all(hit//2==np.arange(len(x0)))
    q=q[hit].get()
    dz=float(np.max(abs(np.array(x0)[:,:6]-q[:,:6])))
    assert dz<1.e-8
    err=[];diff=[]
    for a,i in zip(q,ix):
        r,v,st=measure(a[:9],i,10,12,0.)
        err.append(abs(r-a[13]))
        diff.append(abs(st[10]-a[12]))
    print('shape',dz,'rms error',max(err),'F-C error',max(diff),'tests',len(hit))
    assert max(err)<1.e-7 and max(diff)<1.e-9
    doc=dict(test_number=len(hit),abs_shape_difference=dz,abs_um=max(err),abs_fc_mm=max(diff),
             precision='float64',device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
    Path('runs/r3split_gpucheck.json').write_text(json.dumps(doc,indent=2)+'\n')


def screen(rev,num,seed,cap=384,devicebatch=131072):
    """Keep a quota per proposal distribution, independent of root branch."""
    start=time.monotonic()
    p=allpairs()[::,::(-1 if rev else 1)].copy()
    pool=cp.asarray(p,dtype=cp.int32)
    rng=cp.random.RandomState(seed)
    saved=[];receipt=[]
    for k in range(num):
        typ=k%6
        hist=cp.zeros(7,dtype=cp.int64)
        retained=[]
        for a in range(0,len(pool),devicebatch):
            row=pool[a:a+devicebatch]
            q,s=kernel(row,rng.random_sample((len(row),6)),typ)
            # -1 preconditions, -2 discriminant, -3 thickness/height,
            # -4 power/F-C, -5 rays, 0 curved stop, 10 tangent stop
            stage=cp.where(s==10,6,s+5)
            hist+=cp.bincount(stage,minlength=7)
            valid=cp.flatnonzero(s>=0)
            val=q[valid,9]
            j=cp.argsort(val)[:cap]
            j=valid[j]
            if j.size:
                data=cp.column_stack((q[j],row[j//2],s[j],j%2))
                retained.append(data.get())
        counts=hist.get()
        if not retained:
            receipt.append(dict(style=typ,input=len(pool),bycode=counts.tolist(),retained=0))
            print('screen',rev,k,'no accepted proposal')
            continue
        keep=np.concatenate(retained)
        keep=keep[keep[:,9].argsort()[:cap]]
        assert sum(counts)==len(pool)*2
        saved.append(keep)
        receipt.append(dict(style=typ,input=len(pool),bycode=counts.tolist(),retained=len(keep),
                  min_raw_um=float(keep[0,9]),median_top_um=float(np.median(keep[:,9]))))
        print('screen',rev,k,'valid',counts[-2:].sum(),'retained',len(keep),'um',keep[0,9],
              'elapsed',round(time.monotonic()-start,2),flush=True)
    return np.concatenate(saved),receipt


def run(tag,rev,num,seed,cap):
    print('gpu',cp.cuda.runtime.getDeviceProperties(0)['name'],flush=True)
    check()
    q,rows=screen(rev,num,seed,cap)
    z=q[:,:9].copy()
    i=q[:,16:18].astype(int)
    s=q[:,18].astype(int)
    assert np.all((V[i[:,0]]>V[i[:,1]])==rev)
    np.savez('models/'+tag+'_seeds.npz',z=z,i=i,s=s,data=q[:,9:16],root=q[:,19].astype(int))
    doc=dict(rev=rev,repetitions=num,seed=seed,cap=cap,passes=rows,
             proposed=sum(x['input'] for x in rows),accepted=sum(sum(x['bycode'][-2:])for x in rows),
             n_starts=len(z),n_unique=len(np.unique(i,axis=0)))
    Path('runs/'+tag+'.json').write_text(json.dumps(doc,indent=2)+'\n')


if __name__=='__main__':
    if len(sys.argv)==1:check()
    else:run(sys.argv[1],*map(int,sys.argv[2:]))

