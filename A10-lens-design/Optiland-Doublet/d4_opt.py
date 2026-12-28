"""Common-focus multi-start and fixed-work comparisons for real spectral pairs."""
from d4_native import *
def batch(X,I,slots,n,m,steps=45,eps=1.e-5,amin=.47,mu=2.,damp=.025,limit=1.,mode=0):
    assert X.flags.c_contiguous and X.dtype==float
    L=kernel();p,j,d=ct.c_void_p,ct.c_int,ct.c_double
    f=L.d4_batch;f.restype=None
    f.argtypes=[p]*4+[j]*3+[d]*5+[j,p,p]
    P=nodes(n,m)
    nrows=len(X)
    a=np.ascontiguousarray(G[I] if I.ndim==2 else I,float)
    s=np.ascontiguousarray(slots,np.int32)
    assert X.shape==(nrows,9) and a.shape==(nrows,2,3) and s.shape==(nrows,)
    R=np.empty(nrows);info=np.empty((nrows,32))
    f(X.ctypes.data,a.ctypes.data,s.ctypes.data,P.ctypes.data,nrows,len(P),steps,
      eps,amin,mu,damp,limit,mode,info.ctypes.data,R.ctypes.data)
    return R,info

def route(X,I,S,plan,amin=.47,eps=1.e-5,mode=0,limit=1.,verbose=True):
    steps=[]
    for n,m,count,mu,damp in plan:
        t=time.monotonic()
        R,a=batch(X,I,S,n,m,count,eps,amin,mu,damp,limit,mode)
        if verbose:
            b=R.argmin()
            print('grid',n,m,'n',len(I),min(R),a[b,26:29].round(9),a[b,16],int((R<.01).sum()),round(time.monotonic()-t,2),flush=True)
        steps.append(np.column_stack([R,a[:,[16,26,27,28,29,30]]]))
    return R,a,np.array(steps)


fast=[(3,4,49,1.,.023),(5,6,41,7.,.009)]
polish=[(6,9,36,55.,.009),(10,16,22,440.,.003)]
def store(tag,X,I,S,R,a,hist):
    ix=np.argsort(R,kind='stable')
    np.savez('models/'+tag+'.npz',z=X[ix],I=I[ix],s=S[ix],cost=R[ix],meta=a[ix],trace=hist[:,ix],idx=ix)
    k=int(ix[0]);print('best',tag,R[k],[names[i]for i in I[k]],S[k],X[k],a[k,16],flush=True)
def compare(tag='d4warm',seeds='d4pool',parent='r3limit',amin='.47',emax='.000001'):
    t=time.monotonic();a0,i,m=load(parent)
    data=np.load('models/'+seeds+'.npz')
    M=len(data['I'])+1
    I=np.vstack((i,data['I']))
    X=np.tile(a0,(M,1))
    Y=X.copy()
    Y[1:,:6]=data['z'][:,:6]
    Y[:,3:6]=np.maximum(Y[:,3:6],[.21,.004,.21])
    Y[:,0]=np.maximum(Y[:,0],.0005)
    control=np.tile(X,(4,1));n=2*M
    control[M:n]=Y;control[n+M:]=Y
    control[:,8]=1.-float(emax)
    I=np.tile(I,(4,1))
    S=np.repeat([10,10,0,0],M)
    R,h,track=route(control,I,S,fast+polish,float(amin),float(emax),4)
    store(tag,control,I,S,R,h,track)
    report=[]
    for j in range(4):
        ix=np.arange(j*M,(j+1)*M)
        u=ix[1+R[ix[1:]].argmin()]
        r=R[ix]
        print('arm',j,r.min(),R[u],h[u,27],I[u],flush=True)
        report.append(dict(arm=j,slot=int(S[u]),start='geometry' if not j%2 else 'transfer',baseline=float(r[0]),
               alternate=R[u],slack=h[u,27],pair=[names[b]for b in I[u]],n=M,
               kernel_calls=np.sum(track[:,ix,-1],axis=1).tolist(),n_at_0050=int((r<=.005).sum())))

    Path('runs/'+tag+'_control.json').write_text(json.dumps(dict(arms=report,plan=fast+polish,elapsed=time.monotonic()-t),indent=1)+'\n')

def probe(tag='d4anchor',amin='1.00001',source='d4expand'):
    x,i,_=load('r3limit')
    d=json.loads(Path('runs/'+source+'_seed.json').read_text())['arms']
    S=np.array([0,1,2,3,4,11,0,1,2,3,4,11])
    I=np.tile(i,(len(S),1));A=np.tile(np.array(d['0']['variables']),(len(S),1))
    A[len(S)//2:,8]=-.99999
    R,h,rec=route(A,I,S,fast+polish,amin=float(amin),mode=1)
    store(tag,A,I,S,R,h,rec)
    for s,a,r,k in zip(S,A,R,h):
        print('shape',s,r,'A',k[16],'min',k[27],'f',k[9],'df',k[21],flush=True)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])

