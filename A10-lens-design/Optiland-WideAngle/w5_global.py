"""Compare cost-ranked triples by full GPU enumeration or the same CPU
metric using a whitened 6-dimensional nearest-neighbour oracle. Each
result is only a proposal for the discrete optical continuation."""
from w5_project import *
from duty import pace
KERNEL=r'''
extern "C" __global__ void triangle(const int n,const int row0,const int end,
 const double* __restrict__ ab, const double* __restrict__ ac,const double* __restrict__ bc,
 double* __restrict__ best,int* __restrict__ arg){
  int id=blockIdx.x*8+(threadIdx.x>>5)+row0;if(id>=end)return;
  int i=id/n,j=id%n,lane=threadIdx.x&31;
  int bestk=-1;double val=1.e300;
  for(int k=lane;k<n;k+=32){
    double s=ac[i*n+k]+bc[j*n+k];
    if(s<val){val=s;bestk=k;}
  }
  for(int z=16;z;z/=2){
    double t=__shfl_down_sync(0xffffffff,val,z);
    int kk=__shfl_down_sync(0xffffffff,bestk,z);
    if(t<val||(t==val&&kk<bestk)){val=t;bestk=kk;}
  }
  if(!lane){best[id]=ab[id]+val;arg[id]=bestk;}
}
'''
def gpu(d,V,Q,keep):
    assert os.environ['DEVICE_RMS']=='gpu' and os.environ['NVIDIA_TF32_OVERRIDE']=='0'
    import cupy as cp
    cp.get_default_memory_pool().set_limit(size=1024**3)
    fn=cp.RawKernel(KERNEL,'triangle',options=('--std=c++17','--fmad=false'))
    n=d.shape[1];t=time.monotonic()
    X,Y=cp.asarray(d),cp.asarray(V);C=cp.asarray(Q)
    ab=Y[0,:,None]+Y[1,None,:]+(X[0]@C[:6,6:12])@X[1].T
    ac=(X[0]@C[:6,12:])@X[2].T+Y[2][None,:];bc=(X[1]@C[6:12,12:])@X[2].T
    out=cp.empty(n*n,dtype=cp.float64);idx=cp.empty(n*n,dtype=cp.int32)
    for i in range(0,n*n,65536):
        pace(cp)
        k=min(i+65536,n*n)
        fn(((k-i+7)//8,),(256,),(np.int32(n),np.int32(i),np.int32(k),ab,ac,bc,out,idx))
    cp.cuda.Stream.null.synchronize()
    sample=np.random.default_rng(3334).integers(n*n,size=110)
    q=cp.asarray(sample)
    a=out[q].get();b=idx[q].get()
    check(d,V,Q,np.column_stack((sample//n,sample%n,b)),a,True)
    I=cp.argpartition(out,keep)[:keep]
    cost,loc,ids=out[I].get(),idx[I].get(),I.get()
    pick=np.argsort(cost)
    return np.column_stack((ids//n,ids%n,loc))[pick],cost[pick],dict(engine='gpu_full',count=n**3,
        checked=len(sample),device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
        elapsed=time.monotonic()-t,peak_pool=cp.get_default_memory_pool().total_bytes())
def check(d,V,Q,idx,values,brute=False):
    i,j,k=idx.T;e,f,h=d[0,i],d[1,j],d[2,k]
    ab=V[0,i]+V[1,j]+np.sum((e@Q[:6,6:12])*f,axis=1)
    cross=e@Q[:6,12:]+f@Q[6:12,12:]
    cost=ab+V[2,k]+np.sum(cross*h,axis=1)
    assert np.max(abs(cost-values))<1.e-10
    if brute:
        best=ab+np.min(V[2][None,:]+cross@d[2].T,axis=1)
        assert np.max(abs(best-values))<1.e-10


def host(d,V,Q,b,keep):
    # Given i,j, the k-dependent energy is 1/2 ||d_k L - t||^2-1/2 ||t||^2.
    # Compute the continuous bound in slabs to prune complete (i,j) fibres.
    from scipy.linalg import solve_triangular
    t=time.monotonic();K=Q[12:,12:]
    L=np.linalg.cholesky(K);U=solve_triangular(L,np.eye(6),lower=True).T
    tree=cKDTree(d[2]@L);m=len(d[0]);n=len(d[1]);cnt=0
    winners=np.empty((0,3),int);cost=np.empty(0)
    h1=(b[None,12:]+d[0]@Q[:6,12:])@U;h2=(d[1]@Q[6:12,12:])@U
    a=V[0]-.5*np.sum(h1*h1,axis=1);f=V[1]-.5*np.sum(h2*h2,axis=1)
    M=d[0]@Q[:6,6:12]
    # Start with cheap fibres and maintain a kth threshold with slack for roundoff.
    ix=np.argsort(V[0])
    for start in range(0,m,38):
        row=ix[start:start+38]
        lower=a[row,None]+f[None,:]+M[row]@d[1].T-h1[row]@h2.T
        i,j=np.where(lower<=(max(cost)+1.e-8 if len(cost)>=keep else np.inf))
        if len(i)==0:continue
        i=row[i];X=d[0,i];Y=d[1,j]
        dist,k=tree.query(-h1[i]-h2[j],workers=1)
        cnt+=len(k)
        cp=V[0,i]+V[1,j]+V[2,k]+np.sum(M[i]*Y,axis=1)+np.sum((X@Q[:6,12:]+Y@Q[6:12,12:])*d[2,k],axis=1)
        candidates=np.column_stack([i,j,k]);cost=np.r_[cost,cp];winners=np.vstack((winners,candidates))
        top=np.argsort(cost)[:keep];cost=cost[top];winners=winners[top]
    check(d,V,Q,winners[:30],cost[:30],True)
    return winners,cost,dict(engine='cpu_kdtree',count=m*n*len(d[2]),nearest_queries=cnt,
        checked=min(30,len(cost)),cond=float(np.linalg.cond(K)),elapsed=time.monotonic()-t)
def scan(start,tag,mode='host',ridges='.00000035,.0000018',num='105',grid='0',width='0'):
    assert not Path('models/'+tag+'.npz').exists()
    ref,y,I,free=load_branch(start)
    assert len(free)==3,free
    M=Model(ref,(),(),200,n=6,m=8,disk=int(grid),ds=.125)
    t=time.monotonic();tc=time.process_time();hist=w5_stats.read()
    pt=M.evaluate(y);assert pt is not None
    v=M.var;z=spline(y,free);U0=y[z].reshape(3,6)
    tab,use=catalogue()
    print('tangent base',start,len(use),pt[4],min(pt[2]),flush=True)
    rec=[];top={};calls=0
    for ridge in map(float,ridges.split(',')):
        b,Q,f,S,note=tangent(M,pt,free,ridge)
        d,V=columns(free,tab,use,b,Q,y)
        indices=choices(y,free,tab,use,d,V,b,Q,[int(width)]*3) if int(width) else [np.arange(len(use))]*3
        rows=np.array(indices);d=d[np.arange(3)[:,None],rows];V=V[np.arange(3)[:,None],rows]
        if mode=='gpu':ix,cost,info=gpu(d,V,Q,int(num))
        else:ix,cost,info=host(d,V,Q,b,int(num))
        check(d,V,Q,ix,cost)


        rec.append(dict(ridge=ridge,kkt=note,search=info,prices=cost.tolist()))
        print(ridge,cost[0],info,flush=True)
        for j,(a,p) in enumerate(zip(ix,cost)):
            J=I.copy();J[list(free)]=use[rows[np.arange(3),a]]
            if np.array_equal(G[J[2]],G[J[3]]):continue
            delta=spec(y,J)-y
            step=S@delta[z]+f
            q=y+delta;q[v]+=step
            size=max(abs(step)/M.sc)
            ord=(int(j),float(p),float(size),ridge)
            if tuple(J)not in top or ord<top[tuple(J)][0]:top[tuple(J)]=ord,J,q
    a=sorted(top.values(),key=lambda u:u[0])
    for group,J,_ in a[:6]:print(group,[names[q] for q in J],flush=True)
    np.savez('models/'+tag+'.npz',src=start,ref=ref,x0=y,Y=np.array([q[-1]for q in a]),I=np.array([q[1]for q in a]),info=np.array([q[0]for q in a]))
    report=dict(src=start,k=len(a),rows=rec,free=list(free),anchor=float(pt[4]),grid=int(grid),width=int(width),stats=stat(t,tc,hist,M))
    Path('runs/'+tag+'.json').write_text(json.dumps(report,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':
    print(w5_stats.install(),flush=True)
    scan(*sys.argv[1:])

