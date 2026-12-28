"""Matched FP64 ray budgets with equal ordered pairs. No score from a virtual stop."""
from d4_gpu import *
from d4_inverse import rear,ends
def control(tag='d4GPUPair',pool='d4pool',src='r3limit',policy='ablation'):
    x,i,s=load(src)
    dat=np.load('models/'+pool+'.npz')
    I=np.vstack((i,dat['I']))
    X=np.tile(x,(len(I),1))
    X[:,8]=.999999
    Y=X.copy();Y[1:,:6]=dat['z'][:,:6]
    Y[:,3:6]=np.maximum(Y[:,3:6],[.21,.004,.21])
    Y[:,0]=np.maximum(Y[:,0],.0005)
    Z=X.copy()
    u,b=ends(x,G[i]);arms,disc=rear(X,G[I],u,b)
    best=np.full(len(I),1.e20)
    for z,A,k in arms:
        r=np.sum(((z[:,[2,5]]-x[[2,5]])/[1.,3.])**2,axis=1)
        ok=k&(r<best)&(A>.52)&(A<1.15)&(z[:,5]>.2)&(r<10.)
        Z[ok]=z[ok];best[ok]=r[ok]
    n=len(X)
    if policy=='ablation':
        nameset=['geometry','projected','line_conic']
        grid=[(3,4,37,1.45,.022),(5,6,27,9.,.009)]
        S=np.repeat([10,0],3*n)
        XX=np.tile(np.vstack((X,Y,Z)),(2,1))
        groups=2
    else:
        nameset=['geometry','projected','line_conic']
        grid=[(3,4,40,1.5,.023),(4,5,27,14.,.01)]
        S=np.repeat([1,2,3,4,11],3*n)
        XX=np.tile(np.vstack((X,Y,Z)),(5,1))
        groups=5
    II=np.tile(I,(groups*3,1));ledger=[]
    t0=time.monotonic()
    for it,(a,b,count,scale,lm) in enumerate(grid):
        y,h=solve(XX,II,S,a,b,count,1.e-6,.45,float(scale),float(lm))
        assert np.all(h[:,30]==h[0,30])
        ledger.append(np.column_stack([y,h[:,[16,26,27,28,29,30]]]))
        print('grid',a,b,count,'median merit by arm',np.median(y.reshape(-1,n),1),time.monotonic()-t0,flush=True)

    reports=[]
    ls=np.asarray(ledger)
    np.savez_compressed('runs/'+tag+'_gpu.npz',z=XX,I=II,s=S,table=ls)
    for j in range(3*groups):
        ix=np.arange(j*n,(j+1)*n)
        k=ix[1+y[ix[1:]].argmin()]
        refs=[]
        for b in np.argsort(y[ix])[:10]:
            r=ix[b];v,c,a=trace(XX[r],II[r],int(S[r]),16,32)
            refs.append(dict(index=int(r),score=v@v,slack=min(c),id=[names[x]for x in II[r]],delta=float(v@v-h[r,26])))
        report=dict(i=j,slot=int(S[k]),design=nameset[j%3],budget=ls[:,ix,-1].sum(1).tolist(),
          primary=y[ix[0]],alternate=y[k],feasible005=int(np.sum(y[ix]<.005)),median=float(np.median(y[ix])),
          best_alternate=[names[q]for q in II[k]],checked=refs)
        print(j,report['slot'],report['design'],report['primary'],report['alternate'],report['feasible005'],flush=True)
        reports.append(report)
    assert len(set(tuple(r['budget'])for r in reports))==1
    out=dict(kernel=sha256(source().encode()).hexdigest(),n=n,device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
        first_pair=src,spectral_roots=int(np.sum(best<1.e10)),policy=policy,grid=grid,
        surface_evaluations_per_arm=sum((k*(10 if groups==5 else 9)+1)*n*len(nodes(a,b))*9*4 for a,b,k,_,_ in grid),
        elapsed=time.monotonic()-t0,arms=reports)
    P.joinpath(tag+'_budget.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':control(*sys.argv[1:])

