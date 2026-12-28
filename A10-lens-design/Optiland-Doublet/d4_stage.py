"""Same optical budget ladder for a contracting or an expanding chart."""
from d4_generator import *
def report_rows(name,R,X,I,S,h):
    k=int(np.argmin(R))
    print(name,int(len(R)),int((R<1.e18).sum()),R[k],h[k,16],h[k,27],int(S[k]),[names[p]for p in I[k]],flush=True)
    return dict(count=len(R),finite=int((R<1.e18).sum()),best=float(R[k]),slot=int(S[k]),A=float(h[k,16]),slack=float(h[k,27]),
                pair=[names[p]for p in I[k]],calls=int(h[:,30].sum()),q003=int((R<.003).sum()),q005=int((R<.005).sum()))
def rank(X,I,S,R,ids,limit):
    # Preserve a quota for each glass orientation, and for every stop.
    chosen=set();idx=[]
    order=V[I[:,0]]>V[I[:,1]]
    bucket=np.zeros(128,int)
    for k in np.argsort(R):
        arm=int(S[k])*2+int(order[k])
        if bucket[arm]>=limit or R[k]>1.e10:continue
        key=(int(S[k]),tuple(I[k]))
        if key in chosen:continue
        chosen.add(key);bucket[arm]+=1;idx.append(k)
    return np.array(idx,int)
def scan(src,tag,arms='front',quota='56',amin='auto',stage='full'):
    t=time.monotonic()
    a=np.load('models/'+src+'.npz')
    X=a['z'];N=len(X)
    I=a['I'];q=int(quota)
    if amin=='auto':amin=1.00008 if a['branch']=='expand'else .46
    amin=float(amin)
    if arms=='front':
        k=np.arange(N);j=k[X[:,0]>1.e-6];s=[(k,0),(j,10)]
    else:
        s=[(np.arange(N),int(u))for u in arms.split(',')]
    source=np.concatenate([r for r,_ in s])
    S=np.concatenate([np.full(len(r),j)for r,j in s])
    X=X[source].copy();I=I[source].copy()
    before=[];hist=[];idx=np.arange(len(X))
    np.random.seed(51)
    plan=[(3,4,40,1.4,.022),(4,5,32,7.,.009),(6,8,44,58.,.004),(10,16,22,420.,.002)]
    if stage=='short':plan=plan[:2]

    for l,(n,m,k,mu,lam) in enumerate(plan):
        if l:
            p=rank(X,I,S,R,source,[0,6*q,2*q,q][l])
            X=X[p];I=I[p];source=source[p];S=S[p]
        Z=X.copy();tic=time.process_time()
        R,h=batch(X,I,S,n,m,steps=k,eps=1.e-5,amin=amin,mu=mu,damp=lam,mode=5,limit=.78)
        row=report_rows(tag+'_'+str(l),R,X,I,S,h)
        row.update(grid=[n,m],step=k,elapsed=time.monotonic()-t,cpu=time.process_time()-tic)
        before.append(row)
        hist.append(np.column_stack([source,S,R,h[:,16],h[:,26:31]]))
        order=np.argsort(R)
        np.savez('models/'+tag+'.npz',z=X[order],I=I[order],s=S[order],cost=R[order],meta=h[order],idx=source[order],src=src)
        Path('runs/'+tag+'_path.json').write_text(json.dumps(dict(src=src,tag=tag,rows=before,plan=plan,
          arms=arms,amin=amin,quota=q,start_n=N,unique=int(len(np.unique(a['I'],axis=0)))),indent=1)+'\n')
    np.savez_compressed('runs/'+tag+'_ledger.npz',*hist)
if __name__=='__main__':scan(*sys.argv[1:])

