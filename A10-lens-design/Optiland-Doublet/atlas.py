"""All distinct catalogue pairs. Initial transport preserves d-line ABCD matrix.
The shortlist is selected after nonlinear ray refinement, not a thin-lens proxy."""
from first import *
from project import allpairs
def transfer(z,i,j):
 zz=np.tile(z,(len(j),1));x=(N[i]-1)/(N[j]-1)
 zz[:,:2]*=x[:,:1];zz[:,2]*=x[:,1]
 zz[:,3:6:2]*=N[j]/N[i]
 return zz
def sweep(src,tag,shard,parts,steps):
 x,a,t=load(src);p=allpairs()[shard::parts]
 if V[a[0]]>V[a[1]]:p=p[:,::-1]
 print('gpu',cp.cuda.runtime.getDeviceProperties(0)['name'],'starts',len(p),'basis',src,'slot',t)
 records=[];t0=time.time();size=5120
 for b in range(0,len(p),size):
  i=p[b:b+size]
  s=np.full(len(i),t);z=transfer(x,a,i)
  y,c=optimize(z,i,s,[(12,.09,steps)],ret=True)
  records.append((y,c))
  if b%(size*5)==0:print('coarse',b,np.round(np.nanquantile(c,[0,.01,.10,.5]),6),round(time.time()-t0,2))
 z,c=map(np.concatenate,zip(*records))
 # Store a score per tested pair. All values here include step-dependent penalties.
 np.savez('models/'+tag+'_rough.npz',pair=p.astype(np.int16),proxy=c.astype(np.float32))
 q=np.argsort(c)[:4096]
 i=p[q];s=np.full(len(i),t)
 y,c=optimize(z[q],i,s,[(8,.3,25),(1,.95,20)],ret=True,verbose=True)
 q=np.argsort(c)[:512];i=i[q];s=s[q]
 y,c=optimize(y[q],i,s,[(9,3.,32),(2,4.,20)],ret=True,verbose=True)
 show(y,i,s,c,tag,n=2,keep=256);print('seconds',time.time()-t0)
if __name__=='__main__':sweep(*sys.argv[1:3],*map(int,sys.argv[3:]))
