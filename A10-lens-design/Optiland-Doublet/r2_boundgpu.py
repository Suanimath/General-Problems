"""Full physical material swap intervals on the GPU, no fixed image distance."""
from r2_materialbound import (bracket,Q,box,I,grid,REF,IREF,G,GREF,THICK,mechanical,
                   sorted_glass,prelim,content,ray,names,metric)
from r2_path import sine_cosine
from duty import pace
from pathlib import Path
import cupy as cp
import numpy as np
import json,sys,time,hashlib


def inputs(i,delta,comp):
    n,m=(box(G[i[:,j],1])for j in (0,1))
    c,t=mechanical(n,m,delta,comp)
    x=[np.broadcast_to(v,(len(i),))for v in (w for a in c+t for w in (a.l,a.h))]
    surface=np.ascontiguousarray(np.column_stack(x))
    f,A,_=ray(n,m,c,t)
    assert np.min(f.l)>0.
    s=1./content(f);origin=content(A)*s
    y=0.;p=1.
    index=[np.ones(len(i)),n.l,np.ones(len(i)),m.l,np.ones(len(i))]
    for j in range(4):
        p=p-y*(index[j+1]-index[j])*content(c[j])
        if j<3:y+=content(t[j])*p/index[j+1]
    reference=np.ascontiguousarray(np.column_stack([origin,s,p]))
    return surface,reference


def pack(i,delta,comp,k,pupil,angles,batch=512):
    r,d=inputs(i,delta,comp)
    return raw(np.ascontiguousarray(G[i]),r,d,k,pupil,angles,batch)


def raw(g,r,d,k,pupil,angles,batch=512,extra=False):
    output=[];valid=[]
    assert r.shape==(len(g),14) and d.shape==(len(g),3)
    assert all(v.dtype==np.float64 and v.flags.c_contiguous for v in (r,d,g))
    for j in range(0,len(g),batch):
        pace(cp)
        sl=slice(j,j+batch)
        b=len(g[sl])
        v=cp.ones(b,dtype=cp.int32)
        a=cp.empty((b,3,3,2),dtype=cp.float64)
        k((b,3),(256,),(cp.asarray(g[sl]),cp.asarray(r[sl]),cp.asarray(d[sl]),pupil,angles,a,v))
        output.append(a.get());valid.append(v.get())
    value=np.concatenate(output)
    valid=np.concatenate(valid).astype(bool)
    assert np.isfinite(value[valid]).all()
    assert np.all(value[valid,...,1]>=value[valid,...,0])
    value[~valid]=1.
    u=I(value[...,0],value[...,1])
    a,b,c=[u[:,0,j]+u[:,1,j]+u[:,2,j]for j in range(3)]
    assert np.min(c.l)>0.
    score=(a-b.square()/c)*2500./3.
    boxscore=np.column_stack([np.maximum(0.,score.l),np.maximum(0.,score.h)])
    boxscore[~valid]=[0.,np.inf]
    return (boxscore,valid,(a,b,c))if extra else (boxscore,valid)


def setup():
    k=cp.RawModule(code=Path('r2_boundkernel.cu').read_text(),
       options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
    x,y,w=grid(16,64)
    p=cp.asarray(np.ascontiguousarray(np.column_stack([x,y,w/w.sum()])))
    ang=cp.asarray(np.array([[x.pair()for x in sine_cosine(a)]for a in (0.,1.5,3.)]))
    return k.get_function('allpairs_bound'),p,ang


def run(width,comp_str,size='all',suffix=''):
    t=time.monotonic()
    labels,sep=sorted_glass()
    delta=bracket(Q(width))
    comp=bool(int(comp_str))
    i,stats=prelim(labels,delta,comp)
    K=setup()
    print('GPU directed',cp.cuda.runtime.getDeviceProperties(0)['name'],'ref',IREF,'halfwidth mm',width)
    test=np.vstack([IREF[None],i[::max(len(i)//7,1)]])
    checks,ok=pack(test,bracket(Q(0)),comp,*K)
    print('control',checks[0].tolist())
    assert checks[0,0]<=REF['score'] and checks[0,1]>=REF['score']-1.2e-14
    cpu=[]
    for pair,z,status in zip(test,checks,ok):
        if not status:continue
        p=metric(pair,bracket(Q(0)),comp,grid(16,64),1)
        assert z[0]<=p[1] and p[0]<=z[1],(pair,z,p)
        cpu.append(dict(pair=pair.tolist(),gpu=z.tolist(),cpu=list(p)))
    i=i[(i!=IREF).any(axis=1)]
    if size!='all':i=i[:int(size)]
    scores,valid=pack(i,delta,comp,*K)
    worst=np.argsort(scores[:,0])
    print('time',time.monotonic()-t,'raw count',len(i),'valid',valid.sum(),'unresolved',
          (scores[:,0]<=REF['score']).sum())
    for j in worst[:5]:
        print(scores[j].tolist(),*(names[r]for r in i[j]))
    if size!='all':return
    dest=('r2_compensated'if comp else 'r2_unmoved')+suffix
    out=Path('models/'+dest+'.npz')
    np.savez_compressed(out,i=i,bounds=scores,valid=valid)
    doc=dict(ref='r2edge',delta_mm=width,power_compensation=comp,control_scores=cpu,
         unique_spectra=len(labels),abbe_sep_lower=sep,stats=stats,alternatives=len(i),
         geometric_lower=float(scores[:,0].min()),invalid=int((~valid).sum()),
         unresolved=int((scores[:,0]<=REF['score']).sum()),
         weakest=[dict(first=names[i[j,0]],second=names[i[j,1]],lower=float(scores[j,0]),
            upper=float(scores[j,1])if valid[j]else None)for j in worst[:20]],
         sha256=hashlib.sha256(out.read_bytes()).hexdigest())
    Path('runs/'+dest+'.json').write_text(json.dumps(doc,indent=2)+'\n')


if __name__=='__main__':run(*sys.argv[1:])
