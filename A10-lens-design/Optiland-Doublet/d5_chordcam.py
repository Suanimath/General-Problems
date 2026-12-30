"""Budget-matched optical experiments for the one-chord trust model.
CPU executes the shared CUDA routines serially, GPU is allowed only via gpuq.
"""
from d5_chord import *
import d5_fit as fit
host=os.getenv('DEVICE_RMS')!='gpu'
modes=['gn','reject','profile','frozen','linear']
quick=[(3,4,24,1.4,.023,None)]
short=[(3,4,24,1.4,.023,None),(5,6,16,8.,.009,None)]
paired=fit.paired
sources='d5_sixAll,d5_sizeA,d5_airA,d5_angPilot,d5_fcA,d5_allA'
def cpusource():
    s=Path('d4_solver.cu').read_text()+'\n'+Path('d5_chordstep.h').read_text()
    return core()+r"""
struct index5{int x;};
static thread_local index5 blockIdx{0},blockDim{1},threadIdx{0};
"""+s.replace('accept4','admitChord4').replace('__device__','').replace('__constant__','const').replace('__global__','')+'\n'+Path('d5_track.cpp').read_text().replace('accept4','admitChord4')
@lru_cache(None)
def cpu_kernel():
    lib=compile5('chordcam',cpusource());f=lib.track5
    i,v,d=ct.c_int,ct.c_void_p,ct.c_double
    f.argtypes=[v,v,v,v,i,i,i,d,d,d,d,d,d,i,d,v,v,v]
    f.restype=None
    return f
def fitcpu(X,I,S,n,m,steps,mu,damp,eps,mode,cap=2.,amin=.4,limit=.84,h=2.e-7):
    P=nodes(n,m);B=len(X)
    assert X.flags.c_contiguous and X.dtype==np.float64 and X.shape==(B,9)
    K=np.ascontiguousarray(G[I],float);s=np.ascontiguousarray(S,np.int32)
    a=np.zeros((B,32));r=np.empty(B);c=np.zeros((B,8),np.int32)
    cpu_kernel()(X.ctypes.data,K.ctypes.data,s.ctypes.data,P.ctypes.data,B,len(P),steps,
      eps,amin,mu,damp,limit,h,mode,cap,a.ctypes.data,r.ctypes.data,c.ctypes.data)
    return r,a,c

def samples(n,seed,src):
    rng=np.random.default_rng(seed)
    X=[];S=[];key=[];I=[]
    for j,name in enumerate(src.split(',')):
        a=np.load('models/'+name+'.npz')
        sel=np.flatnonzero(a['s']!=4)
        crit=a['R'] if 'R'in a else a['cost']
        if len(crit.shape)>1:crit=crit[:,0]
        best=sel[np.argsort(crit[sel],kind='stable')]
        mix=np.r_[best[:n//4],rng.choice(best[n//4:],n-n//4,replace=False)]
        X.append(a['z'][mix]);I.append(a['I'][mix]);S.append(a['s'][mix])
        key.extend((j,k) for k in mix)
    return np.concatenate(X),np.concatenate(I),np.concatenate(S).astype(np.int32),np.array(key)
def cmpstat(v,base):
    ok=(v<1.e8)&(base<1.e8)
    ratio=(v[ok]-base[ok])/base[ok];d=v[ok]-base[ok]
    return dict(n=int(sum(ok)),win=int(sum(d< -1.e-8)),loss=int(sum(d>1.e-8)),
        ratio=np.quantile(ratio,[.1,.5,.9]).tolist(),median_delta=float(np.median(d)),
        gain=int(sum(ratio<-.01)),regress=int(sum(ratio>.01)))
def batch(tag='d5_chordpilot',num='8',plan='quick',which='0,1,2,3,4',seed='8102',cap='2.',src=sources):
    assert tag.startswith('d5') and not Path('models/'+tag+'.npz').exists()
    n=int(num);seed=int(seed);cap=float(cap)
    arms=list(map(int,which.split(',')));assert arms[0]==0
    B,I,S,key=samples(n,seed,src)
    import platform
    if host:
        desc=platform.processor() or 'cpu';sig=hashlib.sha256(cpusource().encode()).hexdigest()
        cpu_kernel()
    else:
        from d5_chordgpu import fitgpu,dev,source5
        desc=dev();sig=hashlib.sha256(source5().encode()).hexdigest()
    planlist=globals()[plan]
    cfg=dict(src=src,samples_per_set=n,seed=seed,cap=cap,policy=plan,arms=arms,device=desc,signature=sig,
             precision='FP64',starts=hashlib.sha256(B.tobytes()+I.tobytes()+S.tobytes()).hexdigest(),results={})
    ledger=dict(start=B,I=I,s=S,key=key)
    rows=[];values=[]
    for k in arms:
        X=B.copy();rec=[];cfg['results'][modes[k]]=rec
        for j,(n,m,steps,mu,damp,q) in enumerate(planlist):
            t=time.monotonic()
            eps=max(2.e-7,1.e-5*10**(-max(0,j-1)))
            if host:R,U,C=fitcpu(X,I,S,n,m,steps,mu,damp,eps,k,cap)
            else:R,U,C=fitgpu(X,I,S,n,m,steps,mu,damp,eps,k,cap)
            elapsed=time.monotonic()-t
            assert np.all(U[:,30]==9*steps+1) and np.all(np.isfinite(R))
            ix=np.argsort(R,kind='stable')
            if j==0 and steps>3:assert U[:,28].max()>0
            ok=R<1.e8
            if not k:values.append(R.copy())
            ledger['arm%d_step%d'%(k,j)]=np.column_stack([R,U[:,26:32],C])
            row=dict(k=k,stage=j,count=len(X),n=n,m=m,steps=steps,calls=int(U[:,30].sum()),time=elapsed,
              cost=float(min(R)),raw=float(U[ix[0],26]),slack=float(U[ix[0],27]),valid=int(sum(ok)),
              accepted=float(U[ok,28].mean()),median=float(np.median(R[ok])),below005=int(sum(R<.005)),
              counter=C[:,:7].sum(0).tolist(),vs_gn=cmpstat(R,values[j]))
            rec.append(row)
            print(tag,modes[k],j,'t=%.2f'%elapsed,row['cost'],'n',sum(ok),'median',row['median'],'acc',row['accepted'],
              'cnt',row['counter'],'better',row['vs_gn']['win'],'worse',row['vs_gn']['loss'],flush=True)
        ledger['end'+str(k)]=X.copy()
        checks=fit.assess(X,I,S,ix,12)
        row['retest']=checks
        rows.append(np.column_stack([R,X,I,S,np.full(len(S),k),np.arange(len(S)),U]))
        np.savez_compressed('runs/'+tag+'_ledger.npz',**ledger)
        Path('runs/'+tag+'.json').write_text(json.dumps(cfg,indent=1)+'\n')
    a=np.concatenate(rows);a=a[np.argsort(a[:,0],kind='stable')]
    np.savez_compressed('models/'+tag+'.npz',cost=a[:,0],z=a[:,1:10],I=a[:,10:12].astype(int),s=a[:,12].astype(np.int32),
         group=a[:,13].astype(int),idx=a[:,14].astype(int),meta=a[:,15:])
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
