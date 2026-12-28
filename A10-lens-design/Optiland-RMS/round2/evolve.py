from duty import pace
from solve import *
import cupy as cp
from pathlib import Path
from scipy.spatial import cKDTree
src=Path('trace.cpp').read_text()
src=src[src.index('struct Ray'):src.index('extern "C" void jac')].replace('extern "C" int calc','__device__ int calc').replace('for(int field:{0,7,10,12,14}){','int angles[]={0,7,10,12,14};for(int ii=0;ii<5;ii++){int field=angles[ii];').replace('M_PI','3.141592653589793')
src+="""
extern "C" __global__ void residual(double *Z,double *G,double *P,int N,int it,double *Y,int reps,int batch,double mu){
 int j=blockIdx.x*blockDim.x+threadIdx.x;
 if(j>=batch*reps)return;
 int row=j/reps,idx=j%reps, m=N*30+46;
 double z[25],info[26];
 for(int i=0;i<25;i++)z[i]=Z[25*row+i]+(idx==i+1?2.e-7:0.);
 double *y=Y+j*m;
 if(!calc(z,G+18*row,P,N,it,y,info)){for(int i=0;i<m;i++)y[i]=10.;return;}
 for(int i=m-41;i<m;i++)y[i]*=mu;
}
"""
resid=cp.RawKernel(src,'residual',options=('--std=c++17',))
def optimize(z,I,stages):
 g=cp.asarray(G[I]);z=cp.asarray(z);B=len(z)
 eye=cp.diag(cp.array([1.]*12+[.07]*12+[.8]))
 for k,mu,steps,*beta in stages:
  p,it=grid(k);it+=round((1-beta[0])*100)*10000 if beta else 0;p=cp.asarray(p);n=len(p)
  def evals(x,r):
   y=cp.empty((B,r,n*30+46),dtype=cp.float64)
   resid(((B*r+63)//64,),(64,),(x,g,p,np.int32(n),np.int32(it),y,np.int32(r),np.int32(B),np.float64(mu)))
   return y
  lam=cp.full(B,1.e-8)
  for l in range(steps):
   pace(cp)
   y=evals(z,26)
   if l==0 and not beta:
    i=int(cp.argmin(cp.linalg.norm(y[:,0],axis=1)))
    cpu=ev(z[i].get(),g[i].get(),k)[0];cpu[-41:]*=mu
    assert np.abs(y[i,0].get()-cpu).max()<1.e-9
   f=y[:,:1];J=(y[:,1:]-f)*5.e6
   H=J@J.transpose(0,2,1)+lam[:,None,None]*eye
   rhs=J@f.transpose(0,2,1)
   dx=cp.linalg.solve(H,rhs).reshape(B,25)
   trial=z-dx
   new=evals(trial,1)
   before=(f*f).sum(axis=(1,2));after=(new*new).sum(axis=(1,2))
   take=after<before
   z=cp.where(take[:,None],trial,z)
   lam=cp.clip(lam*cp.where(take,.48,5.),1.e-15,.1)
  costs=cp.sqrt(cp.where(take,after,before)).get()*1000
 return z.get(),costs
U=np.array([[0,12,0],[80,0,-80],[900,-3000,2100]],float)
ok=np.flatnonzero([not n.startswith('MISC:') or n in ('MISC:Gan','MISC:Zelmon','MISC:Vogt-5ppm','MISC:Rubin-clear') for n in names])
excluded=json.load(open("excluded.json")) if Path("excluded.json").exists() else {}
ok=np.array([i for i in ok if names[i] not in excluded])
near=ok[cKDTree(G[ok]@U.T).query(G@U.T,k=120)[1]]
def evolve(B,ng,start):
 rng=np.random.default_rng(5612)
 sources=[load(s)for s in start];T=time.monotonic()
 for gen in range(ng):
  z=[];I=[]
  for l in range(B):
   x,i=sources[l%len(sources)];x=x.copy();i=i.copy()
   if l>=len(sources):
    if rng.random()<.25:
     j=rng.integers(1,6); i[j:]=sources[rng.integers(len(sources))][1][j:]
    for t in range(rng.choice([1,1,1,2,2,3])):
     j=rng.integers(6);i[j]=near[i[j],rng.integers(1,rng.choice([10,35,120]))]
    if rng.random()<.1:x[:12]+=np.repeat(rng.normal(size=6)*.16,2)
   z.append(x);I.append(i)
  I=np.stack(I)
  z,cost=optimize(np.stack(z),I,[(0,.008,32),(1,.05,24),(1,.7,16)])
  pool=[];seen=set()
  for j in cost.argsort()[:B//2]:
   tag=tuple(I[j])
   if tag not in seen:
    seen.add(tag);pool.append((loss(z[j],G[I[j]],2),j))
  order=sorted(t for t in pool if np.isfinite(t[0]))[:B//12]
  sources=[(z[j],I[j])for _,j in order]
  save('gen%02d'%gen,*sources[0])
  np.savez('pool.npz',z=np.stack([x for x,i in sources]),I=np.stack([i for x,i in sources]))
  print(gen,round(time.monotonic()-T,2),cost.min(),order[0][0],order[-1][0],flush=True)
if __name__=='__main__':evolve(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3:])
