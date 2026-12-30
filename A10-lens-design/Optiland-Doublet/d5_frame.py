"""Interval pre-screen of real spot sizes at prescribed Gaussian
responses. All accepted material pairs from d5_mono are eligible for
the screen. Any interval failure remains unclassified.
"""
from d5_quint import *
from r3_glass import pupil
from duty import pace
import os,sys
from collections import Counter
def source(extra=''):
    return '\n'.join([Path('d5_framehost.h').read_text(),
        Path('r3_box.cu').read_text().split('struct Camera')[0],
        Path('d5_framelens.h').read_text(),Path('d5_frameaxis.h').read_text(),extra])
def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()
def hist(a):
    return {int(i):int(w)for i,w in zip(*np.unique(a,return_counts=True))}
def radii():
    seq=[10,5,14,2,8,12,15,3,1,4,6,7,9,11,13,0]
    assert sorted(seq)==list(range(16))
    return np.ascontiguousarray(pupil()[1][seq],float)
def materials(label='d5_mono'):
    p=json.loads(Path(f'runs/{label}.json').read_text())
    a=np.load(f'runs/{label}.npz')
    assert digest(a['mask'])==p['mask_sha256']
    assert p['data_sha256']==digest(np.ascontiguousarray(G[unique],'<f8'))
    ii,jj=np.where(a['mask']);ids=a['ids']
    pairs=np.ascontiguousarray(np.column_stack((ids[ii],ids[jj])),np.int32)
    assert len(pairs)==p['inside'] and np.min(V[pairs[:,1]]-V[pairs[:,0]])>0.
    row=load('d5_bestApex')[1]
    index=np.flatnonzero(np.all(pairs==row,axis=1))
    assert len(index)==1
    return np.array(p['target']),pairs,int(index[0])
@lru_cache(None)
def build(src,device=False):
    if device:
        assert os.getenv('DEVICE_RMS')=='gpu'
        import cupy as cp
        return cp.RawModule(code=src,options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
    dst=Path('runs/d5_fr_'+hashlib.sha256(src.encode()).hexdigest()[:15]+'.so')
    if not dst.exists():
        t=dst.with_suffix('.'+str(os.getpid())+'.so')
        flags=['-ffp-contract=off','-fno-fast-math','-frounding-math','-fno-associative-math','-fno-reciprocal-math']
        subprocess.run(['g++','-O3','-march=native','-std=c++17','-fPIC','-shared',*flags,'-x','c++','-','-o',str(t)],input=src.encode(),check=True)
        t.replace(dst)
    return ct.CDLL(str(dst))
def axis(P,I,f,rad,device=False,limit=.00430057290,src=None):
    if src is None:src=source()
    P=np.ascontiguousarray(P,float);cat=np.ascontiguousarray(G,float)
    I=np.ascontiguousarray(I,np.int32);f=np.ascontiguousarray(f,float)
    assert f.shape==I.shape==(len(I),2) and P.shape==(8,) and cat.shape[1]==3
    assert np.min(f)>0. and np.all(f[:,1]>=f[:,0]) and np.isfinite(f).all()
    lib=build(src,device)
    N=len(I);save=np.zeros((N,12));flags=np.full(N,-1,np.int32)
    if device:
        import cupy as cp
        fn=lib.get_function('frame_axis')
        v,h,r=map(cp.asarray,[P,cat,rad])
        for lo in range(0,N,16384):
            sl=slice(lo,lo+16384);a,b=map(cp.asarray,[I[sl],f[sl]])
            m=len(a);s=cp.zeros((m,12));q=cp.full(m,-1,cp.int32)
            pace(cp)
            fn(((m+63)//64,),(64,),(v,h,a,r,b,np.int32(m),np.int32(len(rad)),np.float64(limit),q,s))
            flags[sl]=q.get();save[sl]=s.get()
    else:
        ptr=ct.c_void_p
        fn=lib.frame_axis;fn.argtypes=[ptr]*5+[ct.c_int,ct.c_int,ct.c_double,ptr,ptr]
        fn.restype=None
        fn(*(a.ctypes.data for a in [P,cat,I,rad,f]),N,len(rad),limit,flags.ctypes.data,save.ctypes.data)
    assert not np.any(flags<0)
    assert np.all(np.isfinite(save[flags==0]))
    return flags,save
def pair(x):return list(map(lambda k:names[k],x))
def proof0(P,ii,F,rows,flags,stats=80):
    # Independent direct check on samples at a midpoint. Reconstruct the
    # inverse in the other polynomial coordinate, without using saved g.
    good=np.flatnonzero((flags==0)|((flags>=6)&(flags<90)))
    rng=np.random.default_rng(215)
    ids=rng.choice(good,min(stats,len(good)),replace=False)
    U=ii[ids]
    r,y,num=roots(params(np.broadcast_to(P,(len(U),8)),U,1),1,gap=True)
    f=F[ids].mean(axis=1)
    assert len(r)==len(ids) and np.all(num==1) and np.array_equal(r,np.arange(len(ids)))
    gcent=(rows[ids,1]+rows[ids,0])*.5
    err=float(np.max(abs(gcent-y[:,1])))
    assert err<2.e-10
    X=recover(y,U,f)
    L=[]
    for x,i,j in zip(X,U,ids):
        try:w,h,m=ref.trace(x,i,10,16,32)
        except ArithmeticError:continue
        y=w.reshape(3,3,-1,2)[0].ravel()
        L.append([y@y-rows[j,3],w@w-rows[j,3]])
        assert L[-1][0]>-1.e-9
    return dict(count=len(ids),traced=len(L),maxgap=err,mincheck=np.min(L,0).tolist())
def run(tag='d5_frame',size='1000',offset='0',label='d5_mono',seed='215'):
    assert not Path('runs/'+tag+'.json').exists()
    tic=time.monotonic()
    dev=os.getenv('DEVICE_RMS')=='gpu';hw='CPU reference'
    if dev:
        import cupy as cp
        hw=cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
    P,cat,index=materials(label)
    rad=radii()
    m=int(size)
    if int(offset)<0:
        ids=np.random.default_rng(int(seed)).permutation(len(cat))[:m]
        ids=np.unique(np.r_[index,ids])
    elif not m:ids=np.arange(len(cat))
    else:ids=np.arange(int(offset),min(len(cat),int(offset)+m))
    ii=cat[ids];f=np.tile([99.,101.],(len(ids),1))
    limit=.0043005729001
    flags,s=axis(P,ii,f,rad,dev,limit)
    checks=proof0(P,ii,f,s,flags)
    cmp=None
    if dev:
        k=np.unique(np.r_[np.linspace(0,len(ids)-1,min(192,len(ids))).astype(int),np.flatnonzero(ids==index)])
        d,r=axis(P,ii[k],f[k],rad,False,limit)
        both=(flags[k]==0)&(d==0)
        cmp=dict(checked=len(k),disagree=int((d!=flags[k]).sum()),
           bounds=float(np.max(abs(s[k[both],3]-r[both,3]),initial=0.)))
    kept=(flags==0)|(flags>=90)
    assert np.all(kept[ids==index])
    out=dict(target=P.tolist(),tags=label,seed=int(seed),index=index,hardware=hw,limit=limit,cmake=digest(np.frombuffer(source().encode(),np.uint8)),
       order=digest(cat),all=len(cat),input=len(ids),processed=digest(ids),cases=hist(flags),
       uncertain=hist(flags[flags>=90]),retained=int(kept.sum()),check=checks,compare=cmp,
       radial=digest(rad),selected=[pair(i)for i in ii[kept][:12]],elapsed=time.monotonic()-tic)
    path=Path('runs/'+tag+'.npz')
    np.savez_compressed(path,ids=ids[kept],pairs=ii[kept],flags=flags,allids=ids,info=s[kept],f=f[kept])
    out['archive']=hashlib.sha256(path.read_bytes()).hexdigest()
    print(out['cases'],out['retained'],checks,cmp,round(out['elapsed'],2),flush=True)
    if index in ids:print('anchor',s[ids==index].ravel(),flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])

