"""Independent host and device inverses at fixed shape. A shared GPUQ
lease covers validation, search and the predeclared follow-up budget."""
import d5_sizegrid as size
from d5_homog import *
from duty import pace
def code():
    return Path('d5_quartic.h').read_text().split('struct D5Model')[0]+Path('d5_size.h').read_text()
@lru_cache(None)
def kernel(dev):
    src=code()
    if dev:
        assert not host
        import cupy as cp
        return cp.RawKernel(src,'size5',options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
    dst=Path('runs/d5_size_'+hashlib.sha256(src.encode()).hexdigest()[:15]+'.so')
    if not dst.exists():
        w=dst.with_suffix('.'+str(os.getpid())+'.so')
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-march=native','-fno-fast-math','-ffp-contract=off',
            '-shared','-x','c++','-','-o',str(w)],input=src.encode(),check=True)
        w.replace(dst)
    fn=ct.CDLL(str(dst)).size5;fn.argtypes=[ct.c_void_p]*3+[ct.c_int];fn.restype=None
    return fn
def params6(target,spec):
    mat=np.asarray(target,float)
    assert mat.shape==(3,2) and np.array_equal(mat[1],[0.,1.])
    if spec=='ax':z=np.eye(4)[:2]
    elif spec=='lat':z=np.eye(4)[2:]
    else:
        w=dict(fc=(1.,-1.),red=(0.,-1.),blue=(1.,0.),second=(1.,1.))
        x,y=spec.split('+')if '+' in spec else (spec,spec)
        z=np.array([[*w[x],0.,0.],[0.,0.,*w[y]]])
    return np.ascontiguousarray(np.r_[mat[[0,2]].ravel(),z.ravel()],float)
def direct(L,geom,target,spec='fc',dev=None):
    if dev is None:dev=not host
    n=len(L);x=np.ascontiguousarray(np.column_stack((L.reshape(n,6),geom)),float)
    p=params6(target,spec);fn=kernel(dev)
    if dev:
        import cupy as cp
        v=cp.asarray(x);t=cp.asarray(p);u=cp.empty((n,11))
        for b in range(0,n,32768):
            m=min(n-b,32768);pace(cp)
            fn(((m+127)//128,),(128,),(v[b:],t,u[b:],np.int32(m)))
        w=u.get()
    else:
        w=np.empty((n,11))
        fn(x.ctypes.data,p.ctypes.data,w.ctypes.data,n)
    return w[:,:10],w[:,10]
def test(tag='d5_sizedirect',n='18000'):
    d=srcdata('d5_bestApex');pool=pairs(1)
    rng=np.random.default_rng(1349)
    ix=rng.choice(len(pool),int(n),replace=False)
    L=G[pool[ix]]
    variants=[('fixed','fc'),('air','blue'),('power','red'),('lens','fc+second'),('edge','ax'),('slope','lat')]
    rec=[]
    for kind,spec in variants:
        p=size.geometry(d,L,kind,ix);mat=d['mat']
        ref,det=hominv(L,p,mat,spec)
        master,r=direct(L,p,mat,spec,False)
        out,t=direct(L,p,mat,spec)
        diff=np.max(abs(ref-out)/(1.+abs(ref)),axis=1)
        ok=viable(out,pool[ix],d['f'])
        d1=np.max(abs(master-out)/(1.+abs(out)),initial=0.)
        mn=np.max(diff[ok],initial=0.)
        print(kind,spec,len(ix),sum(ok),diff.max(),mn,d1,flush=True)
        assert d1<2.e-8 and mn<2.e-7 and np.isfinite(diff).all()
        rec.append(dict(kind=kind,spec=spec,count=len(ix),viable=int(sum(ok)),error=float(mn),broad_error=float(diff.max()),
           kernel_error=float(d1),det_error=float(np.max(abs(det-t)))))
    Path('runs/'+tag+'.json').write_text(json.dumps(dict(seed=1349,data=rec,gpu=not host,
        signature=hashlib.sha256(code().encode()).hexdigest()),indent=1)+'\n')
def launch(tag='d5_sizeGPU',keys='d5_bestApex,mix2',quota='104',sample='0',
           modes='fixed,fixed|blue,air,power,lens,edge,slope,fixed|zero'):
    assert not host
    from d5_atlasrun import equal
    test(tag+'Check','24000')
    size.hominv=direct
    size.search(tag,keys,sample,'176','61278',modes,'-1','1')
    equal(tag,tag+'Equal',int(quota))
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
