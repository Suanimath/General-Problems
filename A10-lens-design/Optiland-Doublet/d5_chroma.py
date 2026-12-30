"""Invert exactly two discrete chromatic functionals of a thick doublet.
The target spectra are calculated by ordinary ABCD products. The inverse
kernel uses two bilinear identities, with no derivative approximation."""
from d5_dual import *
@lru_cache(None)
def chromalib(dev=False):
    src=Path('d5_quartic.h').read_text()+'\n'+Path('d5_chroma.h').read_text()
    if dev:
        assert os.getenv('DEVICE_RMS')=='gpu'
        import cupy as cp
        return cp.RawModule(code=src,options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true')).get_function('match_all5')
    dst=Path('runs/d5_match_'+hashlib.sha256(src.encode()).hexdigest()[:16]+'.so')
    if not dst.exists():
        w=dst.with_suffix('.'+str(os.getpid())+'.so')
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-fno-fast-math','-ffp-contract=off','-march=native','-shared','-x','c++','-','-o',str(w)],input=src.encode(),check=True)
        w.replace(dst)
    a=ct.CDLL(str(dst));p,j=ct.c_void_p,ct.c_int
    a.match_all5.argtypes=[p,j,j,ct.c_double,p,p];a.match_all5.restype=None
    return a.match_all5
def inverse_fc(data,mode=0,limit=128.,dev=False):
    a=np.ascontiguousarray(data,float);N=len(a)
    assert a.shape==(N,19) and np.all(np.isfinite(a))
    k=chromalib(dev)
    if dev:
        import cupy as cp
        from duty import pace
        p=cp.asarray(a);u=cp.empty((N,2,10));t=cp.empty(N,cp.int32)
        for j in range(0,N,32768):
            m=min(32768,N-j);pace(cp)
            k(((m+63)//64,),(64,),(p[j:],np.int32(m),np.int32(mode),np.float64(limit),u[j:],t[j:]))
        cnt=t.get();ix,sub=np.where(cnt[:,None]>np.arange(2));Y=u[cp.asarray(ix),cp.asarray(sub)].get()
    else:
        r=np.empty((N,2,10));cnt=np.zeros(N,np.int32)
        k(a.ctypes.data,N,mode,limit,r.ctypes.data,cnt.ctypes.data)
        ix,sub=np.where(cnt[:,None]>np.arange(2));Y=r[ix,sub]
    return ix,Y,cnt
def spectral_matrices(x,gl,side=0,stage=1.,sensor=None):
    # Ordinary ray matrix multiplication at the three wavelengths, ordered by
    # the input F,d,C records. The final face is determined on the d line.
    x=np.atleast_2d(x)
    f=x[:,8]+100.
    V=np.broadcast_to(gl,(len(x),2,3))
    M=np.ones((len(x),5,3))
    M[:,1::2]=V
    M[:,2,:]+=(1.-np.asarray(stage))[...,None]*(V[np.arange(len(x)),side]-1.)
    a=np.zeros((len(x),3,2))
    b=np.zeros_like(a);a[:,:,0]=1.;b[:,:,1]=1.
    for j in range(4):
        n,m=M[:,j],M[:,j+1]
        if j==3:
            A=a[:,1,0];z=b[:,1,0].copy()
            c=(z+1.)/((1.-n[:,1])*A)
            t=A if sensor is None else np.broadcast_to(sensor,(len(x),))
        else:
            c=x[:,j]*f/100.
            t=x[:,3+j]*10./f
        b=b-((m-n)*c[:,None])[:,:,None]*a
        a=a+(t[:,None]/m)[:,:,None]*b
        if j==1:
            B=a[:,1,0];u=b[:,1,0]
        if j==2:
            k=t/m[:,1]
    return np.column_stack([u,z,B,k,A]),a,b
FC=(1.,0.,-1.)
SC=(1.,-2.,1.)
def spectral_data(x,gl,mode=0,weights=None,side=0,stage=1.,sensor=None):
    r,a,b=spectral_matrices(x,gl,side,stage,sensor)
    if weights is None:weights=(FC,SC if mode else FC)
    w=np.broadcast_to(weights,(len(a),2,3))
    i=int(mode==2);j=int(mode!=1)
    t=np.column_stack([np.sum(w[:,0]*a[:,:,i],1),np.sum(w[:,1]*a[:,:,j],1)])
    if sensor is not None:r[:,4]=sensor
    return np.column_stack([r,t,w.reshape(-1,6)])
def raw_fc(T,I):
    return np.column_stack([G[I].reshape(-1,6),T])
def sample(x,i):
    raw,a,b=spectral_matrices(x,G[i])
    return (abs(raw[:,0])>.01)&(raw[:,4]>.4)&(abs(raw[:,2])>1.e-4)&(raw[:,3]>1.e-8)
def trial_fc(tag='d5_chroma',count='50000',seed='654321'):
    t0=time.monotonic()
    X,I,key,labs=pools()
    rng=np.random.default_rng(int(seed))
    ids=np.sort(rng.choice(len(X),min(len(X),int(count)),replace=False))
    ids=ids[sample(X[ids],I[ids])]
    X=X[ids];I=I[ids]
    f=100.+X[:,8]
    rows=[];allerr=[];dev=not host
    weights=rng.normal(size=(len(X),2,3))
    for j,mode in enumerate([0,1,2,0]):
        w=weights if j==3 else None
        sensor=rng.uniform(.4,2.,len(X)) if j==3 else None
        T=spectral_data(X,G[I],mode,w,sensor=sensor)
        d=raw_fc(T,I)
        r,y,c=inverse_fc(d,mode,128.,dev)
        ok=viable(y,I[r],f[r],False)
        x=recover(y,I[r],f[r])
        diff=np.max(abs(x[:,:6]-X[r,:6])/(1.+abs(X[r,:6])),1)
        tmp=np.full(len(X),np.inf);np.minimum.at(tmp,r,diff)
        ell=ok&(diff>1.e-6)
        alt=int(sum(ell))
        Q=spectral_data(x[ok],G[I[r[ok]]],mode,T[r[ok],7:].reshape(-1,2,3),sensor=T[r[ok],4])
        err=np.max(abs(Q[:,:7]-T[r[ok],:7]),0)
        row=dict(mode=mode,total=len(X),random=j==3,roots=len(y),recovered=int(sum(tmp<1.e-7)),viable=int(sum(ok)),alternate=alt,
                missing=ids[tmp>=1.e-7][:20].tolist(),maxerr=err.tolist(),err=np.quantile(tmp[np.isfinite(tmp)],[.5,.9,.99,.999,1.]).tolist(),
                counts=np.bincount(c).tolist(),elapsed=time.monotonic()-t0)
        if dev:
            r0,y0,c0=inverse_fc(d,mode)
            row.update(countdiff=int(sum(c0!=c)))
            if np.array_equal(r,r0):row.update(errdev=np.max(abs(y0-y),0).tolist())
        rows.append(row);allerr.append(tmp)
        print(j,mode,len(X),row['recovered'],row['viable'],row['alternate'],np.max(err),row['err'][:3],flush=True)
    z,i,slot=load('d5_bestApex');anchor=[]
    for mode in [0,1,2]:
        T=spectral_data(z,G[i],mode);r,Y,c=inverse_fc(raw_fc(T,i[None,:]),mode,128.,dev)
        assert np.any(abs(recover(Y,i[None,:][r],100.+z[8])[:,:6]-z[:6]).max(1)<1.e-6)
        anchor.append(dict(mode=mode,T=T.tolist(),roots=Y.tolist()))
    out=dict(hardware='CPU'if host else'CUDA',runs=rows,n=len(X),seed=int(seed),
        alternatives=int(sum(np.min(allerr,0)<1.e-7)),anchor=anchor)
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
    assert all(row['recovered']>.91*len(X)for row in rows)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
