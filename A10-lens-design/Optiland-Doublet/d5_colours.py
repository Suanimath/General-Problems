"""Element-wise d-line index responses as coordinates of an achromat.

Invert the four index derivatives and Petzval curvature and axial
height together. The chromatic columns include finite thickness.
"""
from d5_quint import *
from d5_jump import pairs,assess0,keep,commit,merge
from d5_fit import host
@lru_cache(None)
def code(dev=False):
    src=Path('d5_quartic.h').read_text()+'\n'+Path('d5_colours.h').read_text()
    if dev:
        import cupy as cp
        assert os.environ['DEVICE_RMS']=='gpu'
        return cp.RawModule(code=src,options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true')).get_function('colour_all5')
    dst=Path('runs/d5_sens_'+hashlib.sha256(src.encode()).hexdigest()[:16]+'.so')
    if not dst.exists():
        w=dst.with_suffix('.'+str(os.getpid())+'.so')
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-fno-fast-math','-ffp-contract=off','-march=native','-shared','-x','c++','-','-o',str(w)],input=src.encode(),check=True)
        w.replace(dst)
    a=ct.CDLL(str(dst));p,j=ct.c_void_p,ct.c_int
    a.colour_all5.argtypes=[p,j,j,ct.c_double,p,p];a.colour_all5.restype=None
    return a.colour_all5
def inverse(d,mode=0,lim=20.,dev=False):
    a=np.ascontiguousarray(d,float)
    assert a.shape==(len(a),8)
    k=code(dev);N=len(a);r=np.zeros((N,5,10));cnt=np.zeros(N,np.int32)
    if dev:
        import cupy as cp
        from duty import pace
        p=cp.asarray(a);u=cp.empty_like(cp.asarray(r));t=cp.empty(N,cp.int32)
        for j in range(0,N,24576):
            m=min(24576,N-j);pace(cp)
            k(((m+63)//64,),(64,),(p[j:],np.int32(m),np.int32(mode),np.float64(lim),u[j:],t[j:]))
        cnt=t.get();ix,sub=np.where(cnt[:,None]>np.arange(5));Y=u[cp.asarray(ix),cp.asarray(sub)].get()
    else:
        k(a.ctypes.data,N,mode,lim,r.ctypes.data,cnt.ctypes.data)
        ix,sub=np.where(cnt[:,None]>np.arange(5));Y=r[ix,sub]
    return ix,Y,cnt
def describe(x,gl,side=0,stage=1.):
    """d-line power/transfer, and analytic first index perturbation.

    Supports a virtual homogeneous shell cut into either element. The
    first two returned columns describe the source glass, the next two
    the other parent, including the effects of the shell when present.
    """
    x=np.atleast_2d(x)
    f=x[:,8]+100.
    R=np.broadcast_to(gl,(len(x),2,3))
    n,m=R[:,:,1].T
    Y=np.zeros((len(x),5,2))
    Y[:,1,0]=1.;Y[:,3,1]=1.
    Y[np.arange(len(x)),2,side]=1.-np.asarray(stage)
    Nd=1.+np.einsum('nlj,nj->nl',Y,(R[:,:,1]-1.))
    d=np.zeros((len(x),4));c=np.zeros_like(d)
    c[:,:3]=x[:,:3]*f[:,None]*.01;d[:,:3]=10.*x[:,3:6]/f[:,None]
    Q=np.array([[1.,0.]])
    U=np.tile(Q,(len(x),1));W=np.tile(Q[:,::-1],(len(x),1))
    P=np.zeros(len(x))
    col=np.zeros((len(x),2,2))
    for l in range(4):
        a,b=Nd[:,l],Nd[:,l+1]
        if l==3:
            A=U[:,0].copy();z=W[:,0].copy()
            c[:,l]=(z+1.)/((1.-m)*A)
        h=c[:,l];phi=(b-a)*h
        # An exact column of the first differential of the transfer.
        delta=(Y[:,l+1,:]/b[:,None]-Y[:,l,:]/a[:,None])*(R[:,:,1]-1.)
        col-=delta[:,:,None]*(W[:,0]+a*h*U[:,0])[:,None,None]*U[:,None,:]
        P+=phi/(a*b)
        W-=U*phi[:,None]
        U+=W*(d[:,l]/b)[:,None]
        if l==0:p=W[:,0].copy()
        if l==1:B=U.copy();v=W.copy()
    return np.column_stack((col.reshape(-1,4),P,A,p,z,B,v))
def dec(G):
    delta=G[...,0]-G[...,2]
    return (G[...,1]-1.)/delta,(G[...,1]-G[...,2])/delta
def xy(D,mode):
    return D[:,([4,5],[7,5],[7,6])[mode]]
def assign(T,catalog,I,mode=0,alpha=0.,regular=0.,method='split'):
    p=G[I];u,t=dec(p);v,q=dec(np.asarray(catalog))
    D=T[:4].reshape(2,2)/v[:,None]
    # Preserve the two index derivatives weighted by physical dispersion.
    # When alpha=1, also preserve the d/C and F/d differential separately
    # unless regularisation suppresses a nearly singular inversion.
    A=D[0]+D[1]
    d=t[:,0]-t[:,1];R=np.broadcast_to(D[0],(len(I),2))
    z=np.array(q)@D-t[:,1,None]*A
    if method=='split':
        k=d/(d*d+float(regular)**2)
        diff=alpha*k[:,None]*(z-d[:,None]*R)
        H=R+diff
    elif method=='fixed':
        H=T[:2]/u[:,0,None]
    elif method=='mixed':
        H=T[:2]/u[:,0,None]*(1.-alpha)+alpha*R
    elif method=='scaled':
        h=(u[:,0]*u[:,1]/(v[0]*v[1]))**(-alpha*.5);H=h[:,None]*R
    elif method=='balanced':
        # Least change of both unweighted columns. Primary chromatic
        # difference is exactly fixed regardless of beta.
        X=u[:,0,None];Y=u[:,1,None]
        H=(X*T[:2]+Y*Y*A-Y*T[2:4])/(X*X+Y*Y)
    else:raise ValueError(method)
    dst=np.stack((H,A-H),1)*u[:,:,None]
    aux=xy(T[None],mode)
    return np.column_stack((p[:,:,1],dst.reshape(-1,4),np.broadcast_to(aux,(len(I),2))))
def trial(tag='d5_colours',size='3000',seed='8224'):
    tic=time.monotonic();dev=not host;X,I,_,_=pools()
    rng=np.random.default_rng(int(seed))
    sel=np.sort(rng.choice(len(X),min(int(size),len(X)),replace=False))
    X=X[sel];I=I[sel]
    f=X[:,8]+100.
    T=describe(X,G[I])
    old=target(X,I)
    discrepancy=np.max(abs(T[:,[8,9,10,11,4,5]]-old[:,[0,1,2,3,6,7]]),0)
    C=T[:,:2]/V[I[:,0],None]+T[:,2:4]/V[I[:,1],None]
    oldc=old[:,4:6]
    err=np.max(abs(C-oldc)/(1.+abs(oldc)))
    print('transfer',discrepancy,err,flush=True)
    assert err<1.e-7
    data=[]
    for j in range(3):
        d=np.column_stack([G[I,1],T[:,:4],xy(T,j)])
        ix,Y,c=inverse(d,j,dev=dev)
        r=recover(Y,I[ix],f[ix])
        good=viable(Y,I[ix],f[ix],False)
        dif=np.max(abs((r[:,:6]-X[ix,:6])/(1.+abs(X[ix,:6]))),axis=1)
        best=np.full(len(X),np.inf)
        np.minimum.at(best,ix,dif)
        q=good&np.all(np.isfinite(r),1)
        y=describe(r[q],G[I[ix[q]]])
        res=np.column_stack([y[:,:4],xy(y,j)])-d[ix[q],2:]
        row=dict(mode=j,total=len(X),roots=len(ix),recovered=int(sum(best<1.e-7)),
             valid=int(q.sum()),distinct=int(sum(good&(dif>=1.e-7))),worst=np.max(abs(res),axis=0).tolist(),
             dist=np.bincount(c).tolist(),closest=np.quantile(best[np.isfinite(best)],[.5,.95,.99,1]).tolist(),
             misses=sel[best>=1.e-7][:14].tolist())
        if dev:
            ia,y0,c0=inverse(d,j)
            row['root_mismatch']=int(sum(c!=c0))
            if np.array_equal(ix,ia):row['dev_error']=float(np.max(abs(Y-y0)))
        data.append(row)
        print(j,len(X),row['recovered'],row['valid'],row['distinct'],row['closest'],max(row['worst']),flush=True)
    x,i,s=load('d5_bestApex')
    T=describe(x,G[i])[0]
    out=dict(seed=int(seed),rows=data,anchor=T.tolist(),transfer=discrepancy.tolist(),chromatic=err,device=dev,
        elapsed=time.monotonic()-tic)
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
    assert all(row['recovered']>.96*len(X) and max(row['worst'])<1.e-5 for row in data)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])

