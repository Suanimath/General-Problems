"""Continuous relaxation constrained to the ordinary catalog hull, with separate strata for atypical materials."""
from evolve import *
from scipy.spatial import ConvexHull
u,d,b=G.T
rare=np.where(((d-b)/(u-b)>.309)|(d>2.11))[0]
regular=np.setdiff1d(ok,rare)
def pack(z,i):
 return np.column_stack([transfer(z,G[i],np.full_like(G[i],1.65)),coords[i].reshape(-1,24)])
def unpack(x,j):
 return transfer(x[:,:33],np.full_like(G[j],1.65),G[j])
def relax(z,I,stages):
 x=cp.asarray(pack(z,I))
 B=len(x);g=cp.zeros(1);free=~cp.asarray(np.isin(I,rare));freeze=free.repeat(3,axis=1)
 eye=cp.diag(cp.asarray([1.]*16+[.08]*16+[1.]+[.4]*24))
 h=coords[regular]
 eq=cp.asarray(ConvexHull(h).equations);norm=eq[:,:3].copy();q=cp.array(h)
 q2=(q*q).sum(1);prod=(norm[:,:,None]*norm[:,None,:]).reshape(-1,9)
 ids=cp.arange(33,57).reshape(8,3)
 def penalty(t,jac):
  a=t[:,33:].reshape(B*8,3)
  viol=cp.maximum(a@norm.T+eq[:,3],0.)*free.reshape(-1,1)
  cost=weight**2*cp.sum(viol**2,axis=1)
  if snap:
   j=cp.argmin(q2-2*a@q.T,axis=1)
   diff=(a-q[j])*free.reshape(-1,1)
   cost+=snap**2*cp.sum(diff*diff,axis=1)
  if not jac:return cost.reshape(B,8).sum(1)
  grad=weight**2*(viol@norm);H=weight**2*((viol>0).astype(cp.float64)@prod).reshape(B,8,3,3)
  if snap:
   grad+=snap**2*diff;H+=snap**2*cp.eye(3)
  return cost.reshape(B,8).sum(1),grad.reshape(B,24),H
 for k,mu,steps,weight,snap in stages:
  lam=cp.full(B,1.e-8)
  for j in range(steps):
   pace(cp)
   y=combined(x,g,k,True,1.,1.,3);f=y[:,0]
   J=y[:,1:,:-53];T=y[:,1:,-53:-1]
   J[:,33:,:]*=freeze[:,:,None];T[:,33:,:]*=freeze[:,:,None]
   a=J@J.transpose(0,2,1)+lam[:,None,None]*eye
   rhs=cp.concatenate((-J@f[:,:-53,None],T),axis=2)
   old,grad,H=penalty(x,True)
   a[:,ids[:,:,None],ids[:,None,:]]+=H
   rhs[:,33:,0]-=grad
   w=cp.linalg.solve(a,rhs)
   H=T.transpose(0,2,1)@w
   b=cp.ascontiguousarray(f[:,-53:-1]+H[:,:,0])
   S=cp.ascontiguousarray(H[:,:,1:])
   eta=cp.empty_like(b)
   dual((B,),(64,),(S,b,eta,np.float64(1/mu**2),np.int32(B),np.int32(12)))
   trial=x+w[:,:,0]-(w[:,:,1:]@eta[:,:,None])[:,:,0]
   f2=combined(trial,g,k,False,1.,1.,3)[:,0]
   v=merit(f,mu)+old;u=merit(f2,mu)+penalty(trial,False)
   take=u<v;x=cp.where(take[:,None],trial,x)
   lam=cp.clip(lam*cp.where(take,.46,4.6),1.e-15,.01)
  print('flow',k,steps,snap,np.nanquantile(cp.minimum(v,u).get()*481.6,[0,.1,.5]))
 return x.get()
def anneal(src,tag,seed):
 rng=np.random.default_rng(seed)
 p=np.load('models/'+src+'.npz')
 z=p['z'];i=p['I']
 x=relax(z,i,[(1,.018,95,.001,0),(2,.055,90,.002,0),(2,.08,60,.003,.00018)])
 np.savez('models/'+tag+'_relax.npz',x=x,I=i)
 tree=cKDTree(coords[regular]);d,j=tree.query(x[:,33:].reshape(-1,8,3),k=14)
 proposals=[np.where(np.isin(i,rare),i,regular[j[:,:,0]])]
 for l in range(5):
  k=(rng.random(i.shape)**2.9*14).astype(int)
  a=regular[np.take_along_axis(j,k[:,:,None],axis=2)[:,:,0]]
  proposals.append(np.where(np.isin(i,rare),i,a))
 J=np.concatenate(proposals);Z=unpack(np.tile(x,(len(proposals),1)),J)
 search.stage(Z,J,tag,[(1,.01,49,3),(1,.065,39,3)],300)
if __name__=='__main__':anneal(sys.argv[1],sys.argv[2],int(sys.argv[3]))
