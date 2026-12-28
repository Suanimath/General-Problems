"""Discrete glass enumeration with quadratic reconstruction and correction
of finite-aperture errors. Each pair has at most two real branches.
Retain balanced per-branch quotas before identical downstream refinement.
"""
from r3_rear_inverse import *
from r3_seed import nodes,table
from gpu import cp
from duty import pace
from hashlib import sha256

K=cp.RawModule(code=Path('model.cpp').read_text()+'\n'+Path('r3_rearquad.cu').read_text(),
        options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))


def config(key='r3focus',mode=0,f=100.999997):
    c,t,g=data(key);n,m=g[:,1]
    c=c*f;t=t/f
    s,k=0.,0.
    if mode==1:
        A,w,*_=surfaces(c,t,n,m)
        s,k=(A.T@(w[:,None]*A))[0]
    if mode==2:s,k=-.6,-.25
    return np.array([f,c[0],c[1],t[0],t[1],n,s,k])


def launch(X,P,motion,kind,reps,gain):
    N=len(P)
    status=cp.zeros(2*N,dtype=cp.int32);out=cp.zeros((2*N,22))
    assert P.dtype==cp.int32 and P.flags.c_contiguous
    pace(cp)
    K.get_function('quadrear')(((2*N+127)//128,),(128,),(table,cp.asarray(P),cp.asarray(X),nodes,
          np.int32(N),np.int32(motion),np.int32(kind),np.int32(reps),np.float64(gain),out,status))
    return out,status


def test():
    from base import measure
    from r3_affine import gauss
    labels=[v['key']for v in read('runs/r3lastangle.json')]
    results=[]
    for key in labels:
        x,p,slot=load(key)
        c,t,g=data(key)
        if x[0]<=0:continue
        n,m=g[:,1]
        ad,bd,cd,_=gauss(c,t,(n,m))
        f=1./(ad*gauss(c,t,(n,m))[-1])
        X=config(key,1,f)
        out,code=launch(X,p.astype(np.int32)[None,:],0,0,1,1.)
        out=out.get();code=code.get()
        if np.max(code)<4:
            print('screen',key,code);continue
        z=out[np.argmin(np.where(code>=4,abs(out[:,2]-x[2]),np.inf))]
        err=max(abs(z[:6]-x[:6]))
        assert err<1.e-7 and z[21]<1.e-8,(key,err,z)
        val,bad,info=measure(z[:9],p,10,k=12,eps=0.)
        assert abs(val-z[10])<1.e-7
        assert abs(z[12]-info[10])<1.e-8
        print(key,'root error',err,'weighted',z[10],'moments',z[14:19])
        results.append(dict(key=key,shape_error=float(err),projected_RMS=float(z[10]),
               estimate=z[14:19].tolist(),error_um=float(abs(val-z[10]))))
    assert 'r3focus'in [r['key']for r in results]
    Path('runs/r3rearquad_check.json').write_text(json.dumps(results,indent=2)+'\n')


def run(tag,key,kind=0,moving=0,mode=0,reps=3,cap=192,step=1,gain=.72):
    t=time.monotonic()
    P=catalog();rev=int(V[load(key)[1][0]]>V[load(key)[1][1]])
    P=P[len(P)//2*rev:len(P)//2*(1+rev):step].copy()
    starts=[];evid=[];ctr=np.zeros(reps+4,dtype=np.int64)
    X=config(key,mode)
    print(cp.cuda.runtime.getDeviceProperties(0)['name'],X)
    for j in range(0,len(P),65536):
        r=P[j:j+65536]
        a,v=launch(X,r,moving,kind,reps,gain)
        h=v.get();ctr+=np.bincount(h,minlength=len(ctr))
        keep=cp.where((v>=4)&(a[:,21]<1.e-7))[0]
        if not len(keep):continue
        # Keep enough from each chunk to recover the exact global order
        # within each of the two quadratic roots.
        for side in [0,1]:
            b=keep[keep%2==side]
            if not len(b):continue
            y=cp.argsort(a[b,9])[:cap]
            b=b[y]
            starts.append(a[b].get());evid.append(b.get()+2*j)
    print('hist',ctr,'seconds',time.monotonic()-t)
    root_count=len(P)*2
    assert int(ctr.sum())==root_count
    doc=dict(reference=key,config=X.tolist(),kind=kind,moving=moving,target_mode=mode,passes=reps,
             gain=gain,stride=step,cap=cap,scheduled=root_count,stage_hist=ctr.tolist(),
             successful_evaluations=int(np.arange(1,1+reps)@ctr[4:]),
             device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
    if starts:
        x=np.concatenate(starts);k=np.concatenate(evid)
        idx=np.lexsort((k,x[:,9]))
        keep0=np.r_[idx[k[idx]%2==0][:cap],idx[k[idx]%2==1][:cap]]
        order=keep0[np.argsort(x[keep0,9],kind='stable')]
        a=x[order];ids=k[order]
        pair=P[ids//2]
        assert np.isfinite(a).all()
        doc.update(selected=len(a),min_proxy=float(a[0,9]),best_pair=[names[l]for l in pair[0]],
                 passes_selected=np.bincount(a[:,19].astype(int),minlength=reps).tolist(),
                 roots=np.bincount(ids%2,minlength=2).tolist(),
                 reconstruction_error_max=float(a[:,21].max()),seconds=time.monotonic()-t)
        print('selected',len(a),doc['best_pair'],a[0,9:13],doc['roots'],doc['passes_selected'])
        np.savez_compressed('models/'+tag+'_seeds.npz',z=a[:,:9],i=pair,s=np.full(len(a),10,dtype=np.int32),
                             values=a[:,9:],id=ids)
    else:doc['selected']=0
    Path('runs/'+tag+'.json').write_text(json.dumps(doc,indent=2)+'\n')


if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:run(*sys.argv[1:3],*map(int,sys.argv[3:9]),*map(float,sys.argv[9:]))

