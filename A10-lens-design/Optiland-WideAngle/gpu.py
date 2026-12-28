from model import *
import cupy as cp
from duty import pace
mod=cp.RawModule(code=Path('wide.cu').read_text(),options=('--std=c++17',))
def invoke(name,n,*args):
 args=[np.int32(v) if isinstance(v,int) else v for v in args]
 mod.get_function(name)(((n+127)//128,),(128,),tuple(args))
def optical(z,g,k=1,jac=False,mu=1.,beta=1.,it=3):
 nodes=cp.asarray(grid(k));N=len(nodes)
 B,dim=z.shape;R=dim+1 if jac else 1;count=N*12;M=count*2+16
 S=cp.empty((B,R,61));T=cp.empty((B,R,59));bad=cp.zeros(B,dtype=cp.int32)
 assert z.dtype==cp.float64 and z.flags.c_contiguous and g.flags.c_contiguous and g.dtype==cp.float64
 assert dim==57 or (dim==33 and g.shape==(B,8,3))
 invoke('prepare',B*R,z,g,MODE,B,dim,R,S,T,bad,efl,fnum)
 if jac:invoke('chain',B*R*59,S,T,B*R,R)
 Y=cp.zeros((B,59 if jac else 1,M));rad=cp.zeros((B,16,count))
 invoke('rays',B*count,S,nodes,B,R,N,MODE,it,0,Y,rad,bad,bad)
 if jac:
  idx=cp.argmax(rad,axis=2).astype(cp.int32)
  invoke('rays',B*16,S,nodes,B,R,N,MODE,it,1,Y,rad,idx,bad)
  X=T@Y
 else:
  X=Y
  X[:,0,-16:]=cp.max(rad,axis=2)
 target=cp.empty((B,R,N*24+57))
 invoke('center',B*R*4,X,target,nodes,B,R,N,bad,float(beta),efl)
 invoke('mech',B*R,S,X,target,B,R,N,MODE,bad,float(mu))
 return target
def test():
 z,i=initial(np.random.default_rng(42),12)
 z=cp.asarray(z);g=cp.asarray(G[i]);y=optical(z,g,2,True,it=5)
 loss=cp.linalg.norm(y[:,0,:-53],axis=1)
 print('device',cp.cuda.runtime.getDeviceProperties(0)['name'],z.dtype,loss)
 j=int(cp.argmin(loss));p=z[j];q=g[j]
 eps=1.e-6; dx=cp.eye(33)*eps
 fd=optical(cp.vstack([p+dx,p-dx]),cp.tile(q,(66,1,1)),2,it=5)[:,0].get()
 num=((fd[:33]-fd[33:])/(2*eps))
 J=y[j,1:].get()
 for selection in (slice(None,-53),slice(-53,None)):
  a,b=J[:,selection],num[:,selection]
  print('error',np.max(abs(a-b)),np.linalg.norm(a-b)/np.linalg.norm(b),np.unravel_index(np.argmax(abs(a-b)),a.shape))
 assert np.linalg.norm(num[:,:-53]-J[:,:-53])<1.e-4*np.linalg.norm(num[:,:-53])
if __name__=='__main__':test()
