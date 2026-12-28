"""FP64 GPU ray grids, signed constraint projection, damped Gauss--Newton."""
from base import *
from duty import pace
from pathlib import Path
import cupy as cp
source=Path('model.cpp').read_text()+r'''
extern "C" __global__ void evaluate(const double *z,const double *g,const int *s,const double *p,int B,int N,int it,int reps,double *y,double eps,int dim) {
 int j=blockIdx.x*blockDim.x+threadIdx.x;
 if(j>=B*reps)return;
 int i=j/reps,h=j%reps,m=N*18+17;
 double x[9];for(int a=0;a<9;a++)x[a]=z[i*dim+a]+(a+1==h?1.e-6:0.);
 double *out=y+j*m;
 if(!calc(x,g+i*6,p,N,s[i],it,out,nullptr,eps)){
   for(int l=0;l<m;l++)out[l]=1.;
 }
}
extern "C" __global__ void dual(const double *M,const double *v,double *lambda,int reps,double shift,int K){
 int i=blockIdx.x,t=threadIdx.x;
 __shared__ double mat[17*17],d[17],w[17];
 for(int j=t;j<17*17;j+=32)mat[j]=M[i*17*17+j];
 if(t<17){d[t]=v[i*17+t];w[t]=0.;}
 __syncwarp();
 for(int m=0;m<reps;m++) {
  double md=0.;
  for(int k=0;k<17;k++){
   double step=fmax(-w[k],d[k]/(mat[18*k]+shift));md+=fabs(step);
   __syncwarp();
   if(t<17)d[t]-=mat[k*17+t]*step;
   if(t==k)w[t]+=step;
   __syncwarp();
  }
  if(md<1.e-14)break;
 }
 if(t<17)lambda[i*17+t]=w[t];
}
'''
mod=cp.RawModule(code=source,options=('--std=c++17',))
def grids(z,g,s,k,eps,jac=False):
 p,it=grid(k);N=len(p);p=cp.asarray(p);B,dim=z.shape
 reps=dim+1 if jac else 1
 assert s.dtype==cp.int32 and z.flags.c_contiguous and g.flags.c_contiguous and z.dtype==g.dtype==cp.float64
 y=cp.empty((B,reps,N*18+NC))
 mod.get_function('evaluate')(((B*reps+63)//64,),(64,),(z,g,s,p,np.int32(B),np.int32(N),np.int32(it),np.int32(reps),y,np.float64(eps),np.int32(dim)))
 if jac:y[:,1:]=(y[:,1:]-y[:,0:1])*1.e6
 return y
def merit(f,mu):return cp.sum(cp.square(f[:,:-NC]),1)+mu*mu*cp.sum(cp.square(cp.maximum(f[:,-NC:],0.)),1)
def optimize(z,i,s,stages,eps=.001,verbose=False,ret=False):
 z=cp.ascontiguousarray(cp.asarray(z));g=cp.ascontiguousarray(cp.asarray(G[i]));s=cp.ascontiguousarray(cp.asarray(s,dtype=cp.int32));B,D=z.shape
 eye=cp.diag(cp.array([1.,1.,1.,.35,1.,.35,1.,2.,.025]))
 for k,mu,steps in stages:
  lam=cp.full(B,1.e-6)
  for it in range(steps):
   pace(cp)
   y=grids(z,g,s,k,eps,True)
   f=y[:,0];J=y[:,1:,:-NC];T=y[:,1:,-NC:]
   A=J@J.transpose(0,2,1)+lam[:,None,None]*eye
   rhs=cp.concatenate((-J@f[:,:-NC,None],T),axis=2)
   w=cp.linalg.solve(A,rhs)
   H=T.transpose(0,2,1)@w
   rhs=cp.ascontiguousarray(f[:,-NC:]+H[:,:,0])
   M=cp.ascontiguousarray(H[:,:,1:])
   dual=cp.empty_like(rhs)
   mod.get_function('dual')((B,),(32,),(M,rhs,dual,np.int32(9),np.float64(1/mu**2),np.int32(NC)))
   step=w[:,:,0]-(w[:,:,1:]@dual[:,:,None])[:,:,0]
   trial=z+step
   f2=grids(trial,g,s,k,eps)[:,0]
   v=merit(f,mu);u=merit(f2,mu);take=(u<v)
   z=cp.where(take[:,None],trial,z)
   lam=cp.clip(lam*cp.where(take,.36,6.),1.e-14,.01)
  if verbose:print('stage',k,mu,steps,np.round(np.nanquantile(cp.sqrt(cp.minimum(u,v)).get()*1e3,[0,.01,.1,.5]),7))
 if ret:
  val=cp.sqrt(merit(grids(z,g,s,k,eps)[:,0],mu)).get()*1e3;return z.get(),val
 return z.get()
def test():
 x,i,s=fixture()
 print('GPU',cp.cuda.runtime.getDeviceProperties(0)['name'],cp.ones(1,dtype=cp.float64).dtype)
 for slot in [5,6,8,0,1,2,3,4]:
  if slot<5:x[2]=x[1];x[4]=.01
  q=grids(cp.asarray(x[None]),cp.asarray(G[i][None]),cp.array([slot],dtype=cp.int32),2,.001,True)[0].get()
  y,_=evalcpu(x,i,slot,2,.001)
  print('validate',slot,abs(q[0]-y).max(),np.linalg.norm(q[0,:-NC])*1e3)
  assert abs(q[0]-y).max()<1.e-10
if __name__=='__main__':test()
