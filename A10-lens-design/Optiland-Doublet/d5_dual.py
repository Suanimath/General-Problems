"""Two reciprocal cubic coordinates and a quadratic front inverse.
Only real glasses and air are written to the physical candidate files.
"""
from d5_cubic import *
@lru_cache(None)
def reciprocal(dev=False):
    src=Path('d5_quartic.h').read_text()+'\n'+Path('d5_reciprocal.h').read_text()
    if dev:
        assert os.getenv('DEVICE_RMS')=='gpu'
        import cupy as cp
        return cp.RawModule(code=src,options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true')).get_function('recip_all5')
    dst=Path('runs/d5_recip_'+hashlib.sha256(src.encode()).hexdigest()[:16]+'.so')
    if not dst.exists():
        w=dst.with_suffix('.'+str(os.getpid())+'.so')
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-fno-fast-math','-ffp-contract=off','-march=native','-shared','-x','c++','-','-o',str(w)],input=src.encode(),check=True)
        w.replace(dst)
    a=ct.CDLL(str(dst));p,j=ct.c_void_p,ct.c_int
    a.recip_all5.argtypes=[p,j,j,ct.c_double,p,p];a.recip_all5.restype=None
    return a.recip_all5
def rs(d,mode=0,limit=64.,dev=False):
    a=np.ascontiguousarray(d,float);N=len(a)
    assert a.shape==(N,9) and np.all(np.isfinite(a))
    if mode==-1:return solve3(a,limit,dev)
    k=reciprocal(dev)
    if dev:
        import cupy as cp
        from duty import pace
        p=cp.asarray(a);u=cp.empty((N,3,10));t=cp.empty(N,cp.int32)
        for j in range(0,N,32768):
            m=min(32768,N-j);pace(cp)
            k(((m+63)//64,),(64,),(p[j:],np.int32(m),np.int32(mode),np.float64(limit),u[j:],t[j:]))
        cnt=t.get();ix,sub=np.where(cnt[:,None]>np.arange(3));Y=u[cp.asarray(ix),cp.asarray(sub)].get()
    else:
        r=np.empty((N,3,10));cnt=np.zeros(N,np.int32)
        k(a.ctypes.data,N,mode,limit,r.ctypes.data,cnt.ctypes.data)
        ix,sub=np.where(cnt[:,None]>np.arange(3));Y=r[ix,sub]
    return ix,Y,cnt
def goals2(x,gl):
    x=np.atleast_2d(x)
    T=describe(x,gl)
    a,_=dec(gl)
    chrom=np.sum(T[:,:4].reshape(-1,2,2)/a[...,None],axis=1)
    k=10.*x[:,5]/((100.+x[:,8])*gl[...,1,1])
    return np.column_stack((T[:,[10,7,8]],k,chrom))
def test(tag='d5_dual',src='d5_cubic'):
    t0=time.monotonic()
    X,I,key,labs=pools()
    T=goals(X,G[I])
    reg=(abs(T[:,0])>.01)&(T[:,2]>.4)&(abs(T[:,1]/G[I[:,1],1]+1.)>1.e-7)
    ix=np.flatnonzero(reg)
    X=X[reg];I=I[reg];T=T[reg];f=100.+X[:,8]
    t2=goals2(X,G[I])
    rows=[];ref=np.full((3,len(X)),np.inf)
    for j,mode in enumerate([-1,0,1]):
        goal=t2 if mode==1 else T
        d=params3(goal,I)
        r,y,c=rs(d,mode,64.,not host)
        ok=viable(y,I[r],f[r],False)
        x=recover(y,I[r],f[r])
        u=goals2 if mode==1 else goals
        diff=np.max(abs(x[:,:6]-X[r,:6])/(1.+abs(X[r,:6])),1)
        np.minimum.at(ref[j],r,diff)
        tmp=ref[j]
        err=np.max(abs(u(x[ok],G[I[r[ok]]])-goal[r[ok]]),0)
        row=dict(mode=mode,total=len(X),roots=len(y),recovered=int(sum(tmp<1.e-7)),viable=int(sum(ok)),alternate=int(sum(ok&(diff>1.e-6))),
                missing=ix[tmp>=1.e-7][:20].tolist(),maxerr=err.tolist(),err=np.quantile(tmp[np.isfinite(tmp)],[.5,.9,.99,.999,1.]).tolist(),
                counts=np.bincount(c).tolist(),elapsed=time.monotonic()-t0)
        if not host:
            r0,y0,c0=rs(d,mode,64.,False)
            row.update(countdiff=int(sum(c0!=c)))
            if np.array_equal(r,r0):row.update(errdev=np.max(abs(y0-y),0).tolist())
        rows.append(row)
        print(mode,len(X),row['recovered'],row['viable'],row['alternate'],np.max(err),row['missing'],flush=True)
    data=json.load(open('runs/'+src+'.json'))
    assert data['n']==len(X)
    out=dict(hardware='CPU'if host else'CUDA',src=src,runs=rows,
        same_two=int(sum(ref[:2].min(0)<1.e-7)),any_three=int(sum(ref.min(0)<1.e-7)),
        diagnostic=ref[:,np.searchsorted(ix,data['ids'])].T.tolist())
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
    print(out['same_two'],out['any_three'],flush=True)
    assert all(z['recovered']>len(X)*.90 for z in rows)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
