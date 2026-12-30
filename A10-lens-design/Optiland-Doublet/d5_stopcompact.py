"""Compact rear search domain from obligatory edge-field chief rays.
Every bound is conditional on the four specified shape coordinates."""
from d5_sagcert import *
def compact_src():
    return '\n'.join([Path('d5_framehost.h').read_text(),Path('r3_box.cu').read_text().split('struct Camera')[0],
        Path('d5_stopcompact.h').read_text()])
def box(P,I,device=False):
    T=np.ascontiguousarray(P,float);C=np.ascontiguousarray(G,float)
    idx=np.ascontiguousarray(I,np.int32);ang=pupil()[2]
    lib=build(compact_src(),device)
    assert idx.shape==(len(I),2) and T.shape==(4,)
    status=np.full(len(I),-1,np.int32);out=np.zeros((len(I),13))
    if device:
        import cupy as cp
        fn=lib.get_function('compact_5')
        p,g,a=map(cp.asarray,[T,C,ang])
        for j in range(0,len(I),32768):
            sl=slice(j,j+32768);d=cp.asarray(idx[sl]);m=len(d)
            h=cp.zeros(m,cp.int32);w=cp.zeros((m,13))
            pace(cp);fn(((m+127)//128,),(128,),(p,g,d,a,np.int32(m),h,w))
            status[sl]=h.get();out[sl]=w.get()
    else:
        p=ct.c_void_p;k=lib.compact_5
        k.argtypes=[p,p,p,p,ct.c_int,p,p];k.restype=None
        k(T.ctypes.data,C.ctypes.data,idx.ctypes.data,ang.ctypes.data,len(I),status.ctypes.data,out.ctypes.data)
    assert np.all(status==0) and np.isfinite(out).all(),hist(status)
    return out
def direct3(T,L):
    # Independent Cartesian Snell at the actual interface.
    N,M=L[:,0,:],L[:,1,:]
    R,H,la,W=T
    si,co=np.sin(np.pi/60),np.cos(np.pi/60)
    x=np.zeros_like(N);p=x+si;z=x+co;one=np.ones_like(N)
    for j,(a,b,c,t) in enumerate(((one,N,R,H),(N,one,1.,W),(one,M,la,0.))):
        pz=np.sqrt(a*a-p*p)
        h=pz-c*p*x
        tau=c*x*x/(h+np.sqrt(h*h-(c*a*x)**2))
        x=x+tau*p;z=tau*pz
        gamma=pz*(1-c*z)-p*c*x
        shift=np.sqrt(b*b-a*a+gamma*gamma)-gamma
        p=p-c*shift*x
        if j==2:
            ll=np.sqrt(b*b-p*p)*x-p*z
            return np.stack([abs(p),abs(x),ll],2)
        x=x+(t-z)*p/np.sqrt(b*b-p*p)
def cover(tag='d5_compactShape',sample='0'):
    P,cat,j=allrows()
    T=P[:4];n=int(sample);tic=time.monotonic()
    dev=os.getenv('DEVICE_RMS')=='gpu'
    ids=np.arange(len(cat)) if n==0 else np.unique(np.r_[j,np.random.default_rng(71844).choice(len(cat),n,replace=False)])
    vals=np.zeros((len(ids),7));off=[]
    for a in range(0,len(ids),65536):
        sl=slice(a,a+65536);I=cat[ids[sl]]
        u=box(T,I,dev);w=u[:,4:].reshape(-1,3,3)
        e=direct3(T,G[I])
        off.append(np.max(abs(e-w),axis=(0,1)))
        vals[sl,:4]=u[:,:4]
        vals[sl,4]=w[:,:,0].max(1)
        vals[sl,5]=w[:,:,1].max(1)
        vals[sl,6]=w[:,:,2].min(1)
    assert np.max(off)<1.e-12 and np.min(vals[:,4:6])>0.
    a=ids.tolist().index(j);z,i,s=load('d5_bestApex')
    f=z[8]+100.;m=G[i,1]
    g,Y,C,t=sg.data(z,G[i][None]);B,b,Z,v=Y[:4]
    m=m[1];w=t/(m+C*Z);A=B+w*Z
    q=1./C;T4=-(q+Z[0])/(A*(m-1))
    assert 0<w[0]<vals[a,0] and abs(T4[0])<vals[a,1] and vals[a,2]<=q[0]<=vals[a,3]
    ix=np.argmax(vals[:,0]);stat=np.quantile(vals,[0,.25,.5,.75,.99,1.],axis=0)
    out=Path('runs/'+tag+'.npz')
    np.savez_compressed(out,ids=ids,vmax=vals[:,0],tmax=vals[:,1],qmax=vals[:,3])
    rep=dict(target=T.tolist(),signature=hashlib.sha256(compact_src().encode()).hexdigest(),hardware='GPU'if dev else 'CPU',
       pairs=len(ids),catalog=digest(cat),spectra=digest(np.ascontiguousarray(G[unique],float)),
       limits=['vmax','abs_tmax','qmin','qmax','max_abs_p3_lower','max_abs_x3_lower','min_ell3_lower'],
       quantiles=stat.tolist(),widest=pair(cat[ids[ix]]),obs=vals[ix].tolist(),max_retrace=np.max(off,0).tolist(),
       anchor=j,reference_limits=vals[a].tolist(),reference=[float(w[0]),float(T4[0]),float(q[0])],
       archive=hashlib.sha256(out.read_bytes()).hexdigest(),elapsed=time.monotonic()-tic)
    print('tested',rep['pairs'],rep['max_retrace'],'smallest peak p3, x3',stat[0,4:6],
        'med',stat[2,:4],'max',stat[-1,:4],rep['widest'],flush=True)
    print('anchor',rep['reference'],rep['reference_limits'],flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(rep,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
