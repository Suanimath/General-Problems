"""Stratified, measured long-track proposals. GPU double precision only.

The raw displacement residual is affine in sensor displacement at a fixed
shape, also after centering all three colours. Its quadratic minimum is
computed exactly for the sampled rays. Constraints here only rank starts.
"""
from far_chart import *
from gpu import cp,grids,merit
from duty import pace
import resource

def probe(x,i,s,k=12):
    x=cp.ascontiguousarray(x)
    g=cp.ascontiguousarray(cp.asarray(G)[i])
    a=grids(x,g,s,k,.00001)[:,0]
    t=x.copy();t[:,6]+=10.
    v=grids(t,g,s,k,.00001)[:,0,:-NC]-a[:,:-NC]
    b=cp.sum(a[:,:-NC]*v,axis=1)
    d=cp.sum(v*v,axis=1)
    focus=cp.clip(-b/cp.maximum(1.e-22,d),-10.,10.)
    x[:,6]+=10.*focus
    a[:,:-NC]+=v*focus[:,None]
    a[:,-NC+4]-=.01*focus
    y=cp.sqrt(merit(a,.17))*1000.
    return x,y

def groups(x,z):
    a,b,A,P,T,gap,D,u,rear,c3,chief,caps=x.T
    band=cp.zeros(len(x),dtype=cp.int32)
    band=cp.where(T>1.6,1,band)
    band=cp.where(T>2.5,2,band)
    band=cp.where(T>5.,3,band)
    band=cp.where(gap>.08,4,band)
    band=cp.where(gap>.25,5,band)
    band=cp.where(gap>.50,6,band)
    band=cp.where(D>.78,7,band)
    band=cp.where((z[:,0]*z[:,1]>0.)&(z[:,2]*c3>0.),8,band)
    band=cp.where(u<.8,9,band)
    band=cp.where(rear<.75,10,band)
    band=cp.where(chief>.80,11,band)
    band=cp.where(a>1.5,12,band)
    return band

def scan(tag,seed,retain,styles):
    assert tag.startswith('far_')
    print('CUDA',cp.cuda.runtime.getDeviceProperties(0)['name'],'float64, EPD=12.5',flush=True)
    P=allpairs()
    n=cp.asarray(N);v=cp.asarray(V);pairs=cp.asarray(P,dtype=cp.int32)
    rng=cp.random.RandomState(seed)
    summaries=[];retained=[]
    clock=time.monotonic()
    for style in styles:
        count=0;admitted=0;trace=0;batch=[]
        for j in range(0,len(pairs),65536):
            pace(cp)
            i=pairs[j:j+65536];i0=i[:,0];i1=i[:,1]
            z,s,h,keep=construct(cp,n[i0],n[i1],v[i0]/v[i1],rng.random_sample((len(i),4)),style)
            count+=len(i)
            idx=cp.flatnonzero(keep)
            admitted+=len(idx)
            if not len(idx):continue
            pace(cp)
            z,i,s,h=z[idx],i[idx],s[idx],h[idx]
            band=groups(h,z)
            z,y=probe(z,i,s)
            idx=cp.flatnonzero(cp.isfinite(y)&(y<1000.))
            trace+=len(idx)
            if len(idx):
                batch.append(cp.column_stack((z[idx],i[idx],s[idx],h[idx],y[idx],band[idx])))
        if not batch:
            print(style,'none',count,admitted,trace,flush=True)
            continue
        pace(cp)
        arr=cp.vstack(batch)
        cost=arr[:,-2];grp=arr[:,-1]
        # Preserve one tail per geometry regime before the nonlinear solve.
        which=[cp.argsort(cost)[:retain]]
        stats=[]
        for k in range(13):
            if k%3==0:pace(cp)
            ids=cp.flatnonzero(grp==k)
            if not len(ids):continue
            best=ids[cp.argsort(cost[ids])[:max(16,retain//9)]]
            which.append(best)
            stats.append(dict(group=k,count=len(ids),best=float(cost[best[0]].item())))
        idx=cp.unique(cp.concatenate(which))
        cand=arr[idx].get()
        retained.append(np.column_stack((cand,np.full(len(cand),style))))
        row=dict(mode=style,samples=count,admitted=admitted,trace=trace,saved=len(cand),
                 best=float(cand[:,-2].min()),groups=stats,elapsed=time.monotonic()-clock,
                 rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.)
        print('mode',style,'count',count,'admitted',admitted,'traced',trace,'saved',len(cand),
              'best um',row['best'],'elapsed',round(row['elapsed'],3),flush=True)
        summaries.append(row)
        del batch,arr,idx,cost,grp
    a=np.vstack(retained)
    order=np.argsort(a[:,-3])
    a=a[order]
    np.savez('models/'+tag+'.npz',z=a[:,:9],i=a[:,9:11].astype(np.int32),s=a[:,11].astype(np.int32),
             shape=a[:,12:24],c=a[:,24],band=a[:,25].astype(int),style=a[:,26].astype(int))
    report=dict(name=tag,seed=seed,quota=retain,pairs=len(P),count=len(a),runs=summaries)
    Path('runs/'+tag+'_scan.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('saved',tag,len(a),flush=True)

if __name__=='__main__':
    scan(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),list(map(int,sys.argv[4:])))
