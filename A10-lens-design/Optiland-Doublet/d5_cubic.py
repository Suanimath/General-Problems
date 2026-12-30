"""Six physical responses: axial momentum after faces two and
three, rear height, Petzval sum, axial and transverse primary colour.
A cubic in momentum after the first refraction gives candidate shapes.
"""
from d5_transplant import *
@lru_cache(None)
def cubelib(dev=False):
    src=Path('d5_quartic.h').read_text()+'\n'+Path('d5_cubic.h').read_text()
    if dev:
        assert os.getenv('DEVICE_RMS')=='gpu'
        import cupy as cp
        return cp.RawModule(code=src,options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true')).get_function('cubic_all5')
    dst=Path('runs/d5_cub_'+hashlib.sha256(src.encode()).hexdigest()[:16]+'.so')
    if not dst.exists():
        w=dst.with_suffix('.'+str(os.getpid())+'.so')
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-fno-fast-math','-ffp-contract=off','-march=native','-shared','-x','c++','-','-o',str(w)],input=src.encode(),check=True)
        w.replace(dst)
    a=ct.CDLL(str(dst));p,j=ct.c_void_p,ct.c_int
    a.cubic_all5.argtypes=[p,j,j,ct.c_double,p,p]
    a.cubic_all5.restype=None
    return a.cubic_all5
def solve3(data,limit=20.,dev=False):
    a=np.ascontiguousarray(data,float);N=len(a)
    assert a.shape==(N,9) and np.all(np.isfinite(a))
    k=cubelib(dev)
    if dev:
        import cupy as cp
        from duty import pace
        p=cp.asarray(a);u=cp.empty((N,3,10));t=cp.empty(N,cp.int32)
        for j in range(0,N,32768):
            m=min(32768,N-j);pace(cp)
            k(((m+63)//64,),(64,),(p[j:],np.int32(m),np.int32(0),np.float64(limit),u[j:],t[j:]))
        cnt=t.get();ix,sub=np.where(cnt[:,None]>np.arange(3));Y=u[cp.asarray(ix),cp.asarray(sub)].get()
    else:
        r=np.empty((N,3,10));cnt=np.empty(N,np.int32)
        k(a.ctypes.data,N,0,limit,r.ctypes.data,cnt.ctypes.data)
        ix,sub=np.where(cnt[:,None]>np.arange(3));Y=r[ix,sub]
    return ix,Y,cnt
def goals(x,gl,side=0,stage=1.):
    T=describe(x,gl,side,stage)
    a,_=dec(gl)
    chrom=np.sum(T[:,:4].reshape(-1,2,2)/a[...,None],axis=1)
    return np.column_stack((T[:,[10,7,5,4]],chrom))
def params3(T,I):
    V1,V2=V[I].T
    return np.column_stack([G[I,1],V2/V1,T[:,:4],T[:,4:]*V2[:,None]])
def validate(xx,ii,f,goal,dev):
    raw=params3(goal,ii)
    r,y,c=solve3(raw,20.,dev)
    X=recover(y,ii[r],f[r]);ok=viable(y,ii[r],f[r],False)
    dst=goals(X[ok],G[ii[r[ok]]])
    diff=np.max(abs(X[:,:6]-xx[r,:6])/(1.+abs(xx[r,:6])),1)
    best=np.full(len(xx),np.inf);np.minimum.at(best,r,diff)
    err=np.max(abs(dst-goal[r[ok]]),0)
    val=dict(n=len(xx),total=len(y),recovered=int(sum(best<1.e-7)),viable=int(sum(ok)),other=int(sum(ok&(diff>1.e-6))),
         maxerr=err.tolist(),deviation=np.quantile(best[np.isfinite(best)],[.5,.9,.99,.999,1.]).tolist(),
         distribution=np.bincount(c).tolist(),missed=np.flatnonzero(best>=1.e-7)[:30].tolist())
    if dev:
        r0,y0,c0=solve3(raw)
        val['replicas']=int(sum(c!=c0))
        if np.array_equal(r,r0):val['gpu_error']=np.max(abs(y-y0),0).tolist()
    return val
def trial(tag='d5_cubic',size='10000',seed='64378'):
    t0=time.monotonic()
    X,I,key,labs=pools()
    rng=np.random.default_rng(int(seed))
    ix=np.sort(rng.choice(len(X),min(len(X),int(size)),replace=False))
    X=X[ix];I=I[ix]
    T=goals(X,G[I])
    d=target(X,I)
    reg=abs(T[:,0])>.01
    assert np.max(abs(d[:,[2,7,6,4,5]]-T[:,[0,2,3,4,5]]))<1.e-6
    reg&=(T[:,2]>.4)&(abs(T[:,1]/G[I[:,1],1]+1.)>1.e-7)
    X=X[reg];I=I[reg];T=T[reg]
    X0,i,s=load('d5_bestApex')
    anch=goals(X0,G[i])[0]
    summary=validate(X,I,100.+X[:,8],T,not host)
    summary.update(dev=not host,anchor=anch.tolist(),elapsed=time.monotonic()-t0,seed=int(seed))
    summary['ids']=ix[reg][summary['missed']].tolist()
    print({k:v for k,v in summary.items()if k not in ('missed','ids')},flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(summary,indent=1)+'\n')
    assert summary['recovered']>.97*len(X) and max(summary['maxerr'])<1.e-6
def pocket3(T,I,X,idx,group,cap,slot=-1,other=False,dev=None):
    if dev is None:dev=not host
    f=X[:,8]+100.
    raw=params3(T,I)
    r,y,c=solve3(raw,20.,dev)
    roots0=len(y)
    ok=viable(y,I[r],f[r])
    r=r[ok];y=y[ok]
    xx=recover(y,I[r],f[r])
    diff=np.max(abs(xx[:,:6]-X[r,:6])/(1.+abs(X[r,:6])),axis=1)
    if other:
        ok=diff>1.e-5
        r=r[ok];y=y[ok];xx=xx[ok];diff=diff[ok]
    s=np.where(xx[:,0]>=0.,10,0).astype(np.int32)if slot<0 else np.full(len(r),slot,np.int32)
    R=assess0(xx,I[r],s)
    good=R[:,0]<1.e8
    rec=np.array([len(I),roots0,len(r),sum(good),sum(good&(R[:,2]>-2.e-7)),
            sum(R[:,0]<.005),sum(good&(R[:,1]<.00430)),sum(c>=2)],int)
    detail=np.column_stack([idx[r],c[r],T[r],y[:,-1],diff])
    return keep((xx,I[r],s,np.full(len(r),group),R,detail),cap),rec
def survey(tag='d5_surv3',keys='d5_bestApex',sample='0',cap='500',seed='7045',modes='actual',slot='-1',change='1'):
    assert not Path('models/'+tag+'.npz').exists()
    q=int(sample);N=int(cap);fside=int(slot)
    info=dict(start=time.monotonic(),device='CPU' if host else 'CUDA',keys=keys,modes=modes,slot=slot,
             sample=q,cap=N,seed=int(seed),change=int(change),runs=[])
    groups=[];pa=pairs(1)
    ix0=load('d5_bestApex')[1]
    for j,k in enumerate(keys.split(',')):
        x,gl,side,stage,src=seeds(k)
        T=goals(x,gl,side,stage)[0]
        sg=1 if T[0]>0 else -1
        ids=np.arange(len(pa))if not q or q>=len(pa) else np.random.default_rng(int(seed)+j).choice(len(pa),q,replace=False)
        for variant in modes.split(','):
            a=None;count=np.zeros(8,int);idx=len(info['runs'])
            for start in range(0,len(ids),40960):
                r=ids[start:start+40960];ii=pa[r,::sg]
                if int(change):
                    ok=(ii!=ix0).any(1)&(G[ii]!=gl).any(axis=(1,2))
                    r=r[ok];ii=ii[ok]
                base=np.broadcast_to(x,(len(r),9))
                goals0=np.tile(T,(len(ii),1))
                if variant=='ratio':
                    goals0[:,4:]*=(dec(gl)[0][1]/V[ii[:,1],None])
                elif variant=='ideal':
                    goals0[:,4:]=0.
                elif variant=='fixed':
                    goals0[:,3]=.65
                elif variant=='flat':
                    goals0[:,3]*=.83
                elif variant=='high':
                    goals0[:,3]*=1.12
                elif variant=='expand':
                    goals0[:,2]=1.02
                elif variant=='actual':pass
                else:raise ValueError(variant)
                cur,n=pocket3(goals0,ii,base,r,idx,N*2,fside)
                count+=n
                if len(cur[0]):a=merge(a,cur,N*4)
            best=None;err=None
            if a is not None:
                a=keep(a,N);groups.append(a)
                old=a[-1][:,2:8];new=goals(a[0],G[a[1]])
                err=np.max(abs(old-new),0).tolist()
                assert max(err)<1.e-6
                best=float(a[4][:,0].min())
            row=dict(key=k,source=src,T=T.tolist(),mode=variant,group=idx,order=sg,counts=count.tolist(),best=best,err=err,
                     retained=len(a[0])if a is not None else 0)
            info['runs'].append(row)
            print(k,variant,count.tolist(),best,round(time.monotonic()-info['start'],2),flush=True)
            if groups:commit(tag,info,groups)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])

