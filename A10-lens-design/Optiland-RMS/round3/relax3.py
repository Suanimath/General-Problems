"""Joint signed-constrained LM with a soft spectral hull. Only for proposing candidates."""
from sweep3 import *
from scipy.spatial import ConvexHull
from itertools import permutations
@lru_cache(None)
def hulldata():
 cat=unique()
 ordinary=cat[~np.isin(cat,rare)]
 return ordinary,ConvexHull(h[ordinary]).equations
def relax(X,fixed,stages):
 x=cp.ascontiguousarray(cp.asarray(X))
 B,D=x.shape
 assert D==43 and fixed.shape==(B,6)
 flag=cp.asarray(~fixed)
 mask=flag.repeat(3,axis=1)[:,:,None]
 eq=cp.asarray(hulldata()[1]);n=eq[:,:3].copy()
 pp=(n[:,:,None]*n[:,None,:]).reshape(-1,9)
 ix=cp.arange(25,43).reshape(6,3)
 eye=cp.diag(cp.asarray([1.]*12+[.08]*12+[1.]+[.6]*18))
 def hull(t):
  v=cp.maximum(t[:,25:].reshape(-1,3)@n.T+eq[:,3],0.)*flag.reshape(-1,1)
  return v,cp.sum(v.reshape(B,-1)**2,axis=1)*coef**2
 for k,mu,steps,nit,coef in stages:
  lam=cp.full(B,1.e-8)
  for it in range(steps):
   pace(cp)
   y=optical(x,cp.zeros(1),k,True,1.,1.,nit)
   y[:,26:]*=mask
   f=y[:,0];J=y[:,1:,:-41];T=y[:,1:,-41:-1]
   A=J@J.transpose(0,2,1)+lam[:,None,None]*eye
   rhs=cp.concatenate((-J@f[:,:-41,None],T),axis=2)
   v,orig=hull(x)
   rhs[:,25:,0]-=(v@n).reshape(B,18)*coef**2
   A[:,ix[:,:,None],ix[:,None,:]]+=((v>0.).astype(cp.float64)@pp).reshape(B,6,3,3)*coef**2
   w=cp.linalg.solve(A,rhs)
   H=T.transpose(0,2,1)@w
   b=cp.ascontiguousarray(f[:,-41:-1]+H[:,:,0]);S=cp.ascontiguousarray(H[:,:,1:])
   eta=cp.empty_like(b)
   dual((B,),(64,),(S,b,eta,np.float64(1/mu**2),np.int32(B),np.int32(8)))
   trial=x+w[:,:,0]-(w[:,:,1:]@eta[:,:,None])[:,:,0]
   f2=optical(trial,cp.zeros(1),k,False,1.,1.,nit)[:,0]
   new=merit(f2,mu)+hull(trial)[1];old=merit(f,mu)+orig
   take=new<old
   x=cp.where(take[:,None],trial,x)
   lam=cp.clip(lam*cp.where(take,.48,4.5),1.e-16,.01)
 cost=cp.sqrt(cp.minimum(new,old)).get()*1e3
 x=x.get()
 np.testing.assert_allclose(x[:,25:].reshape(-1,6,3)[fixed],X[:,25:].reshape(-1,6,3)[fixed],rtol=0,atol=1.e-10)
 return x,cost
def runblocks(X,fix,sched,width=384):
 results=[relax(X[j:j+width],fix[j:j+width],sched) for j in range(0,len(X),width)]
 x,c=map(np.concatenate,zip(*results))
 print('relaxed',len(x),'quantiles',np.round(np.nanquantile(c,[0,.05,.5]),7))
 return x,c
def root(tag,src='bassarab'):
 z,i=load('models/'+src);u=unique()
 r=u[np.isin(u,rare)]
 print('unusual',[(names[m],m) for m in r])
 q=np.load('models/scan_ranks.npz');c=q['c'].reshape(6,-1)
 front1=np.unique(np.r_[r,u[c[0].argsort()[:13]]])
 front2=np.unique(np.r_[r,u[c[1].argsort()[:13]]])
 ij=np.array(list(product(front1,front2)))
 I=np.tile(i,(len(ij),1));I[:,:2]=ij
 I=I[np.all((G[I[:,:2],1]<1.92),axis=1)]
 X=pack(np.tile(z,(len(I),1)),np.tile(i,(len(I),1)))
 X[:,25:31]=h[I[:,:2]].reshape(-1,6)
 fix=np.zeros_like(I,dtype=bool);fix[:,:2]=True
 x,c=runblocks(X,fix,[(4,.006,65,2,.0007),(4,.025,70,2,.002),(6,.14,72,3,.008),(7,.35,46,3,.02)])
 ix=c.argsort()
 for j in ix[:6]:
  print('trial',j,c[j],[names[k]for k in I[j,:2]],np.round(x[j,31:].reshape(4,3).T,4))
 np.savez('models/'+tag+'.npz',x=x,c=c,fixed=fix,I=I)
if __name__=='__main__':root(*sys.argv[1:3])

