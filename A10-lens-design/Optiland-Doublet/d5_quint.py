"""Solve the two primary chromatic targets together with Petzval curvature,
or with paraxial axial height. Both are regular charts, not global bounds.
Independent checks use the ordinary ray-based expansion from d5_stoplaw.
"""
from d5_weld import *
from d4_native import V
@lru_cache(None)
def engine(device=False,gap=False):
    src='\n'.join(Path(k).read_text()for k in ['d5_quartic.h','d5_quint.h'])
    if gap:src+="\n"+Path("d5_gapbridge.h").read_text()
    fn="gap_bridge_many" if gap else "bridge_many"
    if device:
        assert os.getenv('DEVICE_RMS')=='gpu'
        import cupy as cp
        return cp.RawModule(code=src,options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true')).get_function(fn)
    dst=Path('runs/d5_q5_'+hashlib.sha256(src.encode()).hexdigest()[:16]+'.so')
    if not dst.exists():
        w=dst.with_suffix('.'+str(os.getpid())+'.so')
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-fno-fast-math','-ffp-contract=off','-march=native','-shared','-x','c++','-','-o',str(w)],input=src.encode(),check=True)
        w.replace(dst)
    m=ct.CDLL(str(dst));p,j=ct.c_void_p,ct.c_int
    getattr(m,fn).argtypes=[p,j,j,ct.c_double,p,p]
    getattr(m,fn).restype=None
    return getattr(m,fn)
def roots(x,mode,lim=14.,device=False,gap=False):
    solver=engine(device,gap)
    assert np.ndim(x)==2 and x.shape[1]==10
    a=np.ascontiguousarray(x,float);n=len(a)
    if device:
        import cupy as cp
        from duty import pace
        x1=cp.asarray(a);y=cp.empty((n,5,10));z=cp.empty(n,cp.int32)
        for j in range(0,n,32768):
            count=min(n-j,32768);pace(cp)
            solver(((count+63)//64,),(64,),(x1[j:],np.int32(count),np.int32(mode),np.float64(lim),y[j:],z[j:]))
        z=z.get();r,c=np.where(z[:,None]>np.arange(5))
        vals=y[cp.asarray(r),cp.asarray(c)].get()
    else:
        y=np.empty((n,5,10));z=np.empty(n,np.int32)
        solver(a.ctypes.data,n,mode,lim,y.ctypes.data,z.ctypes.data)
        r,c=np.where(z[:,None]>np.arange(5));vals=y[r,c]
    return r,vals,z
def target(x,i):
    x=np.atleast_2d(x)
    f=x[:,8]+100.
    c,t,n,L,d=optical(x,i)
    B,b,u,v=d[:,2].T
    A=d[:,3,0]
    # Use the first variation of optical action across
    # the four d-line refractions and the three finite propagations.
    mono,U,W,pre,*_=moments(x,i)
    P=f*np.sum(c*(1/n[:,:4]-1/n[:,1:]),axis=1)
    assert np.max(abs(P+2*(mono[:,2]-.5*mono[:,3]))/(1+abs(mono[:,2])+abs(mono[:,3])))<1.e-7
    return np.column_stack([B,b/f,u*f,v,U[:,0]-U[:,2],(W[:,0]-W[:,2])/f,P,A])
def params(T,I,mode):
    a,b=I.T
    return np.column_stack([G[a,1],G[b,1],V[b]/V[a],T[:,:4],T[:,4:6]*V[b,None],T[:,6+mode]])
def recover(y,I,f):
    h,g,k,z,A=y.T[:5]
    n,m=G[I,1].T
    f=np.broadcast_to(f,(len(I),))
    return np.column_stack([y[:,5:8]*(100./f[:,None]),f*n*h/10.,f*g/10.,f*m*k/10.,0.*f,.5+0.*f,f-100.])
def viable(y,I,f,caps=True):
    h,g,k,z,A,c1,c2,c3,c4,err=y.T
    n,m=G[I,1].T
    p1=c1-c2+h*(n-1.)*c1*c2
    p2=c3-c4+k*(m-1.)*c3*c4
    v=V[I[:,0]]-V[I[:,1]]
    b=(h*n*f>=1.99999)&(k*m*f>=1.99999)&(g>=-1.e-8)&(g<8.)&(k<9.)&(A>.40)&(A<4.)&(p1*v>0.)&(p2*v<0.)
    if caps:b&=np.max(abs(y[:,5:7]),axis=1)<f/6.25
    return b
def test(tag='d5_quint',count='2000',device='0',chart='thickness'):
    t0=time.monotonic();device=bool(int(device))
    x,i,_,_=pools();rng=np.random.default_rng(8241)
    sel=np.sort(rng.choice(len(i),min(len(i),int(count)),replace=False))
    x=x[sel];i=i[sel]
    c,t,n,L,d=optical(x,i)
    u=(np.min(t[:,:3],axis=1)>=0.)&(abs(d[:,2,0])>.02)&(abs(d[:,2,3])>.02)&(t[:,0]/n[:,1]<1300.)
    x=x[u];i=i[u]
    tx=target(x,i);rows=[]
    for a in [0,1]:
        z=params(tx,i,a);f=x[:,8]+100.
        r,y,num=roots(z,a,device=device,gap=chart=="gap")
        xb=recover(y,i[r],f[r])
        best=np.full(len(x),np.inf)
        diff=np.max(abs(xb[:,:6]-x[r,:6])/(1.+abs(x[r,:6])),1)
        np.minimum.at(best,r,diff)
        fine=np.flatnonzero(viable(y,i[r],f[r],False))
        tt=target(xb[fine],i[r[fine]])
        keep=[0,1,2,3,4,5,6+a]
        err=np.max(abs(tt[:,keep]-tx[r[fine]][:,keep]),0)
        alt=fine[diff[fine]>1.e-6]
        row=dict(mode=a,count=len(x),roots=len(r),recovered=int(sum(best<1.e-7)),valid_geometry=len(fine),extra=len(alt),
                 maxerr=err.tolist(),self_q=np.quantile(best[np.isfinite(best)],[.5,.95,1.]).tolist(),
                 missed=sel[u][best>=1.e-7][:20].tolist(),distribution=np.bincount(num).tolist())
        print(row,flush=True);rows.append(row)
        assert row['recovered']>=.985*len(x) and max(err)<2.e-6
        if device:
            r0,y0,n0=roots(z,a,gap=chart=="gap")
            row['count_difference']=int(np.count_nonzero(num!=n0))
            if np.array_equal(r,r0):row['cpu_delta']=float(np.max(abs(y-y0)))
    Path('runs/'+tag+'.json').write_text(json.dumps(dict(arms=rows,chart=chart,seed=8241,time=time.monotonic()-t0,gpu=device),indent=1)+'\n')
if __name__=='__main__':test(*sys.argv[1:])
