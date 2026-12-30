"""Full-aperture polychromatic merit from five monochromatic numbers
per field. Interpolation over the two physical spectral coordinates of
each element is a search model, not the independent scoring pass.
"""
from d5_weld import *
from d4_front import V
from numpy.polynomial.chebyshev import chebpts1,chebvander
from functools import lru_cache
@lru_cache(None)
def kernels(on_gpu=False):
    src=Path('d5_spectral.cpp').read_text()
    if on_gpu:
        import cupy as cp
        from duty import pace
        m=cp.RawModule(code=src,options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
        return m.get_function('d5_moments')
    dst=Path('runs/d5_moments_'+hashlib.sha256(src.encode()).hexdigest()[:13]+'.so')
    if not dst.exists():
        q=dst.with_suffix('.'+str(os.getpid())+'.so')
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-fno-fast-math','-ffp-contract=off','-march=native','-shared','d5_spectral.cpp','-o',str(q)],check=True)
        q.replace(dst)
    m=ct.CDLL(str(dst));p,j=ct.c_void_p,ct.c_int
    m.d5_moments.argtypes=[p,p,p,j,j,j,p,p];m.d5_moments.restype=None
    return m.d5_moments
def skeleton(x,i):
    c,d,n,L,g=optical(x,i)
    v=(n[0,1:]-n[0,:-1])*c[0]
    h=d[0]/n[0,1:]
    D=g[0,-1,3]-v[-1]*g[0,-1,1]
    t=np.arange(3)*np.pi/120.
    return np.r_[v,h,x[-1]+100.,np.column_stack([np.sin(t),np.cos(t)]).ravel(),D]
def angles(U):
    d=1./(U[...,1]-1.)
    return np.stack([np.broadcast_to(d[...,None],U.shape),(U-U[...,1,None])*d[...,None]],-1)
def spectra(I):
    P=angles(G[I])
    return np.swapaxes(P,-2,-3).reshape((*P.shape[:-3],3,4))
def mono(F,points,params,slot=10,on_gpu=False):
    a=np.ascontiguousarray(params,dtype=float).reshape(-1,4)
    n=len(a);k=kernels(on_gpu)
    if on_gpu:
        import cupy as cp
        from duty import pace
        x=cp.asarray(a);f=cp.asarray(F);p=cp.asarray(points)
        y=cp.zeros((n,15));s=cp.zeros(n,cp.int32)
        for j in range(0,n,8192):
            count=min(n-j,8192);pace(cp)
            k(((count+63)//64,),(64,),(f,x[j:],p,np.int32(len(p)),np.int32(slot),np.int32(count),y[j:],s[j:]))
        y=y.get();s=s.get()
    else:
        y=np.zeros((n,15));s=np.zeros(n,np.int32)
        assert all(b.dtype==float and b.flags.c_contiguous for b in [F,points])
        k(F.ctypes.data,a.ctypes.data,points.ctypes.data,len(points),int(slot),n,y.ctypes.data,s.ctypes.data)
    y[s==0]=np.nan
    return y.reshape((*np.shape(params)[:-1],15))
def momentscore(y):
    d=y.reshape(*y.shape[:-1],3,5)
    yy=d.sum(-3)
    a,p,u,v,w=np.moveaxis(yy,-1,0)
    C=np.sum(w-p*p/3.,axis=-1)
    B=np.sum(v-a*p/3.,axis=-1)
    A=np.sum(u-a*a/3.,axis=-1)
    return (A-B*B/C)*(2500./9.),-B/C,C
@lru_cache(None)
def interpolation(n):
    t=chebpts1(n)
    return t,np.linalg.inv(chebvander(t,n-1))
def mesh(center,width,dims):
    p=[c+w*interpolation(n)[0]for c,w,n in zip(center,width,dims)]
    return np.stack(np.meshgrid(*p,indexing='ij'),axis=-1)
def factor(x,center,width,dims):
    prod=np.ones((len(x),1))
    for j,(c,w,n) in enumerate(zip(center,width,dims)):
        y=chebvander((x[:,j]-c)/w,n-1)@interpolation(n)[1]
        prod=(prod[:,:,None]*y[:,None,:]).reshape(len(x),-1)
    return prod
def build(F,nodes,slot,lo,hi,dims,on_gpu=False):
    cen=(lo+hi)*.5;w=np.maximum((hi-lo)*.5,1.e-10)
    X=mesh(cen,w,dims)
    y=mono(F,nodes,X,slot=slot,on_gpu=on_gpu)
    return cen,w,dims,y.reshape(dims[0]*dims[1],dims[2]*dims[3],15)
def guess(approx,X):
    center,width,dims,U=approx
    inp=np.reshape(X,(-1,4))
    A=factor(inp[:,:2],center[:2],width[:2],dims[:2])
    B=factor(inp[:,2:],center[2:],width[2:],dims[2:])
    Y=np.zeros((len(inp),15))
    for j in range(15):
        Y[:,j]=np.sum((A@np.ascontiguousarray(U[:,:,j]))*B,axis=1)
    return Y.reshape((*X.shape[:-1],15))
def replacements(x,i,I):
    f,h,k=frame(x,i)
    return join(f[0],h[0],k[0],I)
def test(tag='d5_spectral',base='d5_bestApex',on_gpu='0',size='1500'):
    device=bool(int(on_gpu));ns=int(size)
    assert not device or os.getenv('DEVICE_RMS')=='gpu'
    tic=time.monotonic()
    x,i,s=load(base)
    assert s in (0,10)
    F=skeleton(x,i)
    pts=nodes(6,10)
    rng=np.random.default_rng(823432)
    cat=np.array(unique);a=angles(G[cat]);b=angles(G[i])
    charts=[]
    for width in (.04,.12,.24,.55):
        il=[]
        for j in range(2):
            good=(abs(a[:,1,0]-b[j,1,0])<=width)&(np.max(abs(a[:,:,1]-b[j,:,1]),axis=1)<width*.09)
            il.append(cat[good])
        I=np.column_stack([rng.choice(y,ns)for y in il])
        I[0]=i
        X=spectra(I);Y=mono(F,pts,X,s,device)
        J,df,det=momentscore(Y)
        rows=replacements(x,i,I)
        errors=[];dferr=[]
        for q in range(0,len(X),max(1,len(X)//96)):
            try:r,g,u=ref.trace(rows[q],I[q],s,6,10)
            except ArithmeticError:continue
            errors.append([abs(r@r-J[q])/max(.001,r@r),abs(r@r-J[q])])
            dferr.append(abs(u[21]-df[q]))
        assert errors and np.max(np.array(errors)[:,0])<1.e-8
        info=dict(width=width,catalog_sizes=[len(q)for q in il],valid=int(np.isfinite(J).sum()),samples=len(X),checks=len(errors),
           score_errors=np.max(errors,0).tolist(),focus_error=max(dferr),anchor=[J[0],df[0]],models=[])
        print('chart',width,info['catalog_sizes'],info['valid'],info['score_errors'],info['focus_error'],flush=True)
        lo=X.min(axis=(0,1));hi=X.max(axis=(0,1))
        for n,m in [(4,3),(6,4),(8,5),(10,7),(14,8)]:
            fit0=build(F,pts,s,lo,hi,(n,m,n,m),device)
            total=n*m*n*m
            invalid=int(np.sum(~np.isfinite(fit0[-1][...,0])))
            row=dict(size=[n,m],mono_calls=total,failed=invalid)
            if invalid:info['models'].append(row);break
            scales=guess(fit0,X);q,p,det2=momentscore(scales)
            valid=np.isfinite(J)
            err=abs(J[valid]-q[valid])
            top=np.argsort(J)[:min(40,int(sum(valid)))]
            row.update(absolute=np.quantile(err,[0.,.5,.90,.99,1.]).tolist(),
                relative=np.quantile(err/np.maximum(.001,J[valid]),[.5,.99,1.]).tolist(),
                top40=float(np.max(abs(J[top]-q[top]))),best=[float(min(q[valid])),float(min(J[valid]))],
                anchor_err=float(q[0]-J[0]))
            info['models'].append(row)
            print(n,m,'max err',row['absolute'][-1],'top',row['top40'],'anchor',row['anchor_err'],flush=True)
        charts.append(info)
    out=dict(anchor=base,seed=823432,hardware='CPU'if not device else 'CUDA',elapsed=time.monotonic()-tic,charts=charts)
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':test(*sys.argv[1:])

