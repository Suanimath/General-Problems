"""Minimize each three-material profile without a 1,484 cubed array.

Split the third unary term between the two cross terms. The sum of the
separate minima bounds their joint minimum from below. Any split works.
Retain a small numerical cushion in the rejection test.
"""
import itertools,csv
from curvature import *
from duty import pace
import cupy as cp

minimum=cp.RawKernel(r'''
extern "C" __global__ void fiber(const long long *idx,const double *pair,const double *third,
 const double *left,const double *right,int n,double *scores,int *best) {
  int p=blockIdx.x,t=threadIdx.x,b=idx[p],i=b/n,j=b%n;
  double lo=1.e290; int which=-1;
  for (int k=t;k<n;k+=128){
     double z=third[k]+left[i*n+k]+right[j*n+k];
     if(z<lo){lo=z;which=k;}
  }
  __shared__ double v[128]; __shared__ int m[128];
  v[t]=lo;m[t]=which; __syncthreads();
  for(int l=64;l;l/=2){
    if(t<l && v[t+l]<v[t]){v[t]=v[t+l];m[t]=m[t+l];}
    __syncthreads();
  }
  if(!t){scores[p]=v[0]+pair[b];best[p]=m[0];}
}''','fiber')


def solve(pair,e,A,B,top=6):
    n=len(e)
    assert pair.shape==A.shape==B.shape==(n,n)
    pair,A,B=map(cp.ascontiguousarray,(pair,A,B))
    def exact(rows):
        rows=cp.ascontiguousarray(rows,dtype=cp.int64)
        scores=cp.empty(len(rows));ks=cp.empty(len(rows),dtype=cp.int32)
        for j in range(0,len(rows),65000):
            pace(cp)
            size=min(65000,len(rows)-j)
            minimum((size,),(128,),(rows[j:],pair,e,A,B,np.int32(n),scores[j:],ks[j:]))
        return scores,ks
    def relaxed(eta):
        u=cp.min(A+eta*e,axis=1)
        v=cp.min(B+(1.-eta)*e,axis=1)
        return pair+u[:,None]+v[None,:]
    L=relaxed(.5)
    # Obtain an upper threshold from distinct rows of the lower envelope.
    s=cp.argmin(L,axis=1)
    r=cp.argsort(L[cp.arange(n),s])[:min(128,n)]
    ub=cp.sort(exact(n*r+s[r])[0])[top-1]
    def active():
        return cp.flatnonzero(L.ravel()<=ub+1.e-10)
    rows=active()
    first=len(rows)
    if first>4000:
        for eta in (.15,.85):
            L=cp.maximum(L,relaxed(eta))
        rows=active()
    assert len(rows)>=top
    out,choice=exact(rows)
    assert float(cp.min(out- L.ravel()[rows]).item())>=-1.e-9
    rank=cp.argsort(out)[:top]
    q=cp.stack([rows[rank]//n,rows[rank]%n,choice[rank],out[rank]],axis=1).get()
    assert q[-1,-1]<=float(ub.item())+1.e-10
    return q,first,len(rows)


def regression():
    rng=np.random.default_rng(3600588)
    cases=[]
    for n in (13,37,85,157,173):
        p,a,b=rng.standard_normal((3,n,n))*.001;e=rng.standard_normal(n)*.003
        if n==173:e[:]=0.
        scores=p[:,:,None]+a[:,None,:]+b[None,:,:]+e
        ref=np.min(scores,axis=2)
        rows=np.argsort(ref.ravel())[:6]
        q,first,count=solve(*[cp.asarray(x)for x in (p,e,a,b)])
        xx=q[:,:3].astype(int)
        err=float(np.max(abs(q[:,-1]-ref.ravel()[rows])))
        assert np.array_equal(rows,xx[:,0]*n+xx[:,1])
        assert err<1.e-12 and np.max(abs(scores[tuple(xx.T)]-q[:,-1]))<1.e-12
        cases.append(dict(n=n,triples=n**3,max_abs=err,first=first,second=count))
        print(cases[-1],flush=True)
    Path('runs/triple_test.json').write_text(json.dumps(cases,indent=2)+'\n')

def search(src,mode,reg=1.):
    d=np.load('models/'+src+'_curvature.npz')
    idx=d['I']
    assert len(universe)==1485 and np.isin(idx,universe).all()
    menu=np.stack([universe[universe!=j]for j in idx])
    x=features[menu]-features[idx][:,None]
    R=d['R'+str(mode)];b=d['u'+str(mode)];T=d['T'+str(mode)]
    columns=np.array([np.r_[j*3:j*3+3,j*3+24:j*3+27]for j in range(8)])
    cost=[];pen=[];order=[];mix={}
    for j,z in enumerate(x):
        col=columns[j]
        move=np.max(abs(z@T[:,col].T),axis=1)
        # The independent penalties are part of the search model only.
        charge=reg*(3e-7*move**2+6e-8*move**4+4e-7*np.sum(z[:,:3]**2,axis=1))
        val=(z@b[col])+.5*((z@R[np.ix_(col,col)])*z).sum(axis=1)+charge
        assert np.isfinite(val).all()
        cost.append(cp.asarray(val));pen.append(charge)
        order.append(int(np.sum(val<val.min()+.00004)))
    gpu=cp.asarray(x)
    for i,j in itertools.combinations(range(8),2):
        pace(cp)
        mix[i,j]=gpu[i]@cp.asarray(R[np.ix_(columns[i],columns[j])])@gpu[j].T
    def pair(i,j):
        return mix[i,j] if i<j else mix[j,i].T
    rows=[];start=time.monotonic()
    n=len(menu[0])
    for triple in itertools.combinations(range(8),3):
        pace(cp)
        i,j,k=sorted(triple,key=lambda a:-order[a])
        P=cost[i][:,None]+cost[j][None,:]+pair(i,j)
        sol,first,live=solve(P,cost[k],pair(i,k),pair(j,k))
        for rank,(r,s,t,val) in enumerate(sol):
            ids=idx.copy();charge=0.
            for pos,u in zip((i,j,k),(int(r),int(s),int(t))):
                ids[pos]=menu[pos,u];charge+=pen[pos][u]
            z=features[ids]-features[idx]
            delta=np.r_[z[:,:3].ravel(),z[:,3:].ravel()]
            assert abs(val-charge-b@delta-.5*delta@R@delta)<1.e-10
            step=T@delta
            rows.append(dict(src=src,mode=mode,reg=reg,triple=''.join(str(a+1)for a in triple),
                final_axis=k+1,rank=rank,first_bound=first,final_bound=live,
                delta=val,penalty=charge,largest_step=np.max(abs(step)),materials=' + '.join(names[l] for l in ids)))
    tag=src+'_'+str(mode)+'_'+str(reg).replace('.','p')
    with open('runs/triple_'+tag+'.csv','w',newline='')as f:
        writer=csv.DictWriter(f,list(rows[0]));writer.writeheader();writer.writerows(rows)
    print('triples',tag,'profiles',n**3*56,'surviving fibers',sum(r['final_bound'] for r in rows if r['rank']==0),
          'lowest penalized change',min(r['delta'] for r in rows),'wall',round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    print('device',cp.cuda.runtime.getDeviceProperties(0)['name'],'float64')
    for arg in sys.argv[1:]:
        if arg=='test':regression();continue
        name,m,l=arg.split(':')
        search(name,int(m),float(l))

