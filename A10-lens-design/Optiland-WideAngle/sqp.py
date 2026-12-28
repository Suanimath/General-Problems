from gpu import *
dual=cp.RawKernel(r'''
extern "C" __global__ void project(const double *S,const double *b,double *out,double shift,int B,int sweeps){
 // Each block maintains residual b - S lambda with 52 lanes. Only nonzero coordinate changes cost an update.
 int j=blockIdx.x,t=threadIdx.x;
 if(j>=B)return;
 __shared__ double m[2704],d[52],z[52];
 for(int i=t;i<2704;i+=64)m[i]=S[2704*j+i];
 if(t<52){d[t]=b[j*52+t];z[t]=0.;}
 __syncthreads();
 for(int sweep=0;sweep<sweeps;sweep++){
  for(int k=0;k<52;k++){
   double delta=fmax(-z[k],d[k]/(m[53*k]+shift));
   __syncthreads();
   if(t<52 && delta!=0.)d[t]-=m[52*k+t]*delta;
   if(t==k)z[t]+=delta;
   __syncthreads();
  }
 }
 if(t<52)out[j*52+t]=z[t];
}
''','project')
def merit(f,mu):
 return cp.sum(f[:,:-53]**2,axis=1)+mu**2*cp.sum(cp.maximum(0.,f[:,-53:-1])**2,axis=1)
def tune(Z,I,stages,verbose=False):
 z=cp.ascontiguousarray(cp.asarray(Z));g=cp.asarray(G[I])
 B=len(z)
 eye=cp.diag(cp.asarray([1.]*16+[.08]*16+[1.]))
 for k,mu,steps,nit in stages:
  lam=cp.full(B,1.e-8)
  for it in range(steps):
   pace(cp)
   y=optical(z,g,k,True,1.,1.,nit)
   f=y[:,0]
   J=y[:,1:,:-53];T=y[:,1:,-53:-1]
   A=J@J.transpose(0,2,1)+lam[:,None,None]*eye
   rhs=cp.concatenate((-J@f[:,:-53,None],T),axis=2)
   w=cp.linalg.solve(A,rhs)
   H=T.transpose(0,2,1)@w
   b=cp.ascontiguousarray(f[:,-53:-1]+H[:,:,0])
   S=cp.ascontiguousarray(H[:,:,1:])
   eta=cp.empty_like(b)
   dual((B,),(64,),(S,b,eta,np.float64(1/mu**2),np.int32(B),np.int32(10)))
   step=w[:,:,0]-(w[:,:,1:]@eta[:,:,None])[:,:,0]
   trial=z+step
   f2=optical(trial,g,k,False,1.,1.,nit)[:,0]
   v=merit(f,mu);u=merit(f2,mu)
   take=u<v
   z=cp.where(take[:,None],trial,z)
   lam=cp.clip(lam*cp.where(take,.46,4.6),1.e-15,.01)
  if verbose:print(k,mu,steps,np.round(np.nanquantile(cp.sqrt(cp.minimum(u,v)).get()*1e3,[0,.01,.1,.5]),7))
 return z.get()
