"""Implicit ray derivatives for GPU. Polar quadrature centered separately per field."""
from evolve import *
mod=cp.RawModule(code=Path('adjoint.cu').read_text(),options=('--std=c++17',))
def invoke(name,n,*args):
 args=[np.int32(v) if isinstance(v,int) else v for v in args]
 mod.get_function(name)(((n+127)//128,),(128,),tuple(args))
assert MODE
efl=float(os.getenv('EFL','49.512'))
fnum=float(os.getenv('FNUM','4.079'))
def optical(z,g,k=4,jac=False,mu=1.,beta=1.,it=2):
 nodes=cp.asarray(grid(k)[0]);N=len(nodes)
 B,dim=z.shape;R=dim+1 if jac else 1;count=N*15;M=count*2+12
 S=cp.empty((B,R,47));T=cp.empty((B,R,45));bad=cp.zeros(B,dtype=cp.int32)
 assert z.dtype==cp.float64 and z.flags.c_contiguous and g.flags.c_contiguous and g.dtype==cp.float64
 assert dim==43 or (dim==25 and g.shape==(B,6,3))
 invoke('prepare',B*R,z,g,MODE,B,dim,R,S,T,bad,efl,fnum)
 if jac:invoke('chain',B*R*45,S,T,B*R,R)
 Y=cp.zeros((B,45 if jac else 1,M));rad=cp.zeros((B,12,count))
 invoke('rays',B*count,S,nodes,B,R,N,MODE,it,0,Y,rad,bad,bad)
 if jac:
  idx=cp.argmax(rad,axis=2).astype(cp.int32)
  invoke('rays',B*12,S,nodes,B,R,N,MODE,it,1,Y,rad,idx,bad)
  X=T@Y
 else:
  X=Y
  X[:,0,-12:]=cp.max(rad,axis=2)
 target=cp.empty((B,R,N*30+46))
 invoke('center',B*R*5,X,target,nodes,B,R,N,bad,float(beta),efl)
 invoke('mech',B*R,S,X,target,B,R,N,MODE,bad,float(mu))
 return target
def test(label):
 z,i=load(label);g=G[i]
 p=cp.asarray(z[None].copy());q=cp.asarray(g[None].copy())
 y=optical(p,q,13,True,it=5)[0].get();y0=optical(p,q,13,False,it=5)[0].get()
 r=ev(z,g,13)[0];dr=ev(z,g,13,True)
 print(label,'RMS',np.linalg.norm(y[0])*1000,np.linalg.norm(r)*1000,'retrace',abs(y[0]-y0).max(),'vs cpu',abs(y[0]-r).max())
 # Validate all geometric columns by central differences of the GPU value and via CPU.
 eps=2.e-7
 delta=cp.eye(25)*eps
 both=cp.vstack([p+delta,p-delta])
 fd=optical(both,cp.tile(q,(50,1,1)),13,it=5)[:,0].get()
 num=((fd[:25]-fd[25:])/(2*eps)).T
 J=y[1:].T
 for selection in (slice(None,-41),slice(-41,None)):
  a,b,c=J[selection],num[selection],dr[selection]
  print('error',np.max(abs(a-b)),np.linalg.norm(a-b)/np.linalg.norm(b),'vs cpu',np.linalg.norm(a-c)/np.linalg.norm(c))
  print('worst',np.unravel_index(np.argmax(abs(a-b)),a.shape))
 print('column error',np.round(np.linalg.norm(num[:-41]-J[:-41],axis=0)/np.maximum(1e-8,np.linalg.norm(num[:-41],axis=0)),7))
 assert np.linalg.norm(num[:-41]-J[:-41])<1.e-5*np.linalg.norm(num[:-41])
def bench(label,n):
 z,i=load(label);g=G[i]
 p=cp.asarray(np.tile(z,(n,1)));q=cp.asarray(np.tile(g,(n,1,1)))
 for k in [4,6]:
  nodes=cp.asarray(grid(k)[0]);N=len(nodes)
  y=cp.empty((n,26,N*30+46))
  for which in ['grad','value','fd']:
   times=[]
   for l in range(6):
    pace(cp);cp.cuda.Stream.null.synchronize();t=time.monotonic()
    if which=='fd':
     resid(((n*26+63)//64,),(64,),(p,q,nodes,np.int32(N),np.int32(grid(k)[1]),y,np.int32(26),np.int32(n),np.float64(1.)))
    else:optical(p,q,k,which=='grad')
    cp.cuda.Stream.null.synchronize();times.append(time.monotonic()-t)
   print(k,which,np.median(times[1:])*1.e3)
if __name__=='__main__':
 test(sys.argv[1])
 if len(sys.argv)>2:bench(sys.argv[1],int(sys.argv[2]))
