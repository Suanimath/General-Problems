"""GPU continuation over actual six-glass prescriptions, with signed mechanical rows."""
from p4_fast import *
def run(src,dst,start='0',stop='10000',warm='geometry',limit='910',count='580'):
    p=dict(np.load('models/'+src+'.npz'))
    base=dict(np.load('models/'+str(p['src'])+'.npz'))
    index=np.arange(len(p['x']))[int(start):int(stop)]
    X=p['x'][index].copy();I=p['I'][index].copy()
    x0=base['x'][p['anchor'][index]]
    assert np.max(abs(X[:,25:]-h[I].reshape(len(I),-1)))<1.e-10
    if warm=='geometry':X[:,:25]=x0[:,:25]
    elif warm=='mix':X[:,:25]=.63*X[:,:25]+.37*x0[:,:25]
    elif warm!='joint':raise ValueError(warm)
    tic=time.monotonic();ledger=[];doc=[]
    for phase,(k,weight,n,damp,cnt) in enumerate([(5,1.1,34,.00035,15),(7,5.,32,.00011,17),(7,24.,37,.00004,23),(13,80.,24,.000011,35)]):
        n0=len(X);bs=min(int(count),{5:648,7:448,13:228}[k])
        values=[]
        for j in range(0,n0,bs):
            y,r=optimize(X[j:j+bs],k,n,weight,damp,cycles=cnt,aim=4)
            X[j:j+bs]=y;values.append(r)
            if j%max(bs*3,1)==0:
                print(dst,phase,j,n0,r[:,0].min(),np.median(r[:,0]),round(time.monotonic()-tic,2),flush=True)
        v=np.vstack(values);order=np.argsort(v[:,0])
        nnext=[max(int(limit),n0//3),int(limit),int(int(limit)*.40),int(int(limit)*.21)][phase]
        keep=[];seen=set()
        for j in order:
            mat=tuple(I[j])
            if mat in seen or v[j,-1]:continue
            keep.append(j);seen.add(mat)
            if len(keep)>=nnext:break
        led=np.column_stack((index,v));ledger.append(led)
        assert keep
        X=np.ascontiguousarray(X[keep]);I=I[keep];index=index[keep]

        j=keep[0]
        row=dict(phase=phase,level=k,n=n0,iterations=n,mu=weight,selected=len(index),
              accepted_mean=float(v[:,3].mean()),lost=int(v[:,-1].sum()),best=float(v[j,0]),slack=float(v[j,2]),
              elapsed=time.monotonic()-tic,ids=desc(I[0]))
        doc.append(row)
        print('lead',row,flush=True)
        np.savez_compressed('models/'+dst+'.npz',src=src,x=X,I=I,idx=index,raw=v[keep])
        np.savez_compressed('runs/'+dst+'_stages.npz',*ledger)
        save('runs/'+dst+'_GPU.json',dict(kernel=hashlib.sha256(source().encode()).hexdigest(),src=src,mode=warm,
            start=int(start),stop=int(stop),device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
            records=doc,precision='FP64',duty=os.getenv('RMS_DUTY')))
if __name__=='__main__':run(*sys.argv[1:])

