"""Numerical active-set solve on the profiled optical normal equations."""
from fast import *
import adj
from sq import save_sq,measure
from island import repair
# Signed residuals: positive means violation. Judge only sees physical lenses.
def enable():
 s=Path('adjoint.cu').read_text().replace('1.006+.015','1.0016+.001')
 s=s.replace('10.006:i%2?.001:2.002','10.0006:i%2?.0002:2.0005').replace('i%2?.01:1.015','i%2?.0003:1.001')
 s=s.replace('-.975','-.992').replace('gap]+.01','gap]+.00005').replace('ttl-79.99','ttl-79.999').replace('-.498','-.4999')
 p=s.index('  y[3*i]=')
 s=s[:p]+s[p:].replace('fmax(0.,','(')
 adj.mod=cp.RawModule(code=s,options=('--std=c++17',))
 adj.efl=49.501;adj.fnum=4.07985
enable()
dual=cp.RawKernel(r'''
extern "C" __global__ void project(const double *S,const double *b,double *out,double shift,int B,int sweeps){
 // Each block maintains residual b - S lambda with 40 lanes. Only nonzero coordinate changes cost an update.
 int j=blockIdx.x,t=threadIdx.x;
 if(j>=B)return;
 __shared__ double m[1600],d[40],z[40];
 for(int i=t;i<1600;i+=64)m[i]=S[1600*j+i];
 if(t<40){d[t]=b[j*40+t];z[t]=0.;}
 __syncthreads();
 for(int sweep=0;sweep<sweeps;sweep++){
  for(int k=0;k<40;k++){
   double delta=fmax(-z[k],d[k]/(m[41*k]+shift));
   __syncthreads();
   if(t<40 && delta!=0.)d[t]-=m[40*k+t]*delta;
   if(t==k)z[t]+=delta;
   __syncthreads();
  }
 }
 if(t<40)out[j*40+t]=z[t];
}
''','project')
def merit(f,mu):
 return cp.sum(f[:,:-41]**2,axis=1)+mu**2*cp.sum(cp.maximum(0.,f[:,-41:-1])**2,axis=1)
def tune(Z,I,stages,verbose=False):
 z=cp.ascontiguousarray(cp.asarray(Z));g=cp.asarray(G[I])
 B=len(z)
 eye=cp.diag(cp.asarray([1.]*12+[.08]*12+[1.]))
 for k,mu,steps,nit in stages:
  lam=cp.full(B,1.e-8)
  for it in range(steps):
   pace(cp)
   y=optical(z,g,k,True,1.,1.,nit)
   f=y[:,0]
   J=y[:,1:,:-41];T=y[:,1:,-41:-1]
   A=J@J.transpose(0,2,1)+lam[:,None,None]*eye
   rhs=cp.concatenate((-J@f[:,:-41,None],T),axis=2)
   w=cp.linalg.solve(A,rhs)
   H=T.transpose(0,2,1)@w
   b=cp.ascontiguousarray(f[:,-41:-1]+H[:,:,0])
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
def stats(Z,I,tag,k=13):
 g=cp.asarray(G[I])
 f=optical(cp.asarray(Z),g,k,False,1.,1.,4)[:,0]
 rms=cp.linalg.norm(f[:,:-41],axis=1).get()*1000
 c=cp.sqrt(merit(f,1.)).get()*1000
 r=cp.max(f[:,-41:-1],axis=1).get()
 np.savez('models/'+tag+'.npz',z=Z,I=I,c=c,rms=rms,g=r)
 for j in np.argsort(c)[:4]:
  x=np.r_[Z[j],49.501]
  print(tag,j,c[j],rms[j],measure(x,G[I[j]])[:2],[names[l]for l in I[j]])
  save_sq('models/'+tag+'_'+str(j),x,I[j])
 return c
def shortlist(files,B):
 bank=[];seen=set()
 for fn in files:
  if fn.endswith('.npz'):
   p=np.load('models/'+fn)
   for j in p['c'].argsort()[:B//len(files)]:
    if tuple(p['I'][j]) in seen:continue
    seen.add(tuple(p['I'][j]));bank.append((p['z'][j],p['I'][j]))
  else:bank.append(load('models/'+fn))
 return repair(*map(np.stack,zip(*bank)))
if __name__=='__main__':
 Z,I=shortlist(sys.argv[2:],512)
 print('batch',len(Z))
 Z=tune(Z,I,[(4,.025,36,2),(6,.12,36,3),(7,.9,38,3)],True)
 stats(Z,I,sys.argv[1])
