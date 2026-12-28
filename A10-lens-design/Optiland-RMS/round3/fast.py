"""GPU nonlinear optimization in raw lens or reduced optical coordinates."""
from adj import optical,efl,fnum
from physical import *
from diversity import diverse
def pack(z,I):
 return np.column_stack((transport(z,G[I],np.full_like(G[I],1.65)),coords(G[I]).reshape(-1,18)))
def snap(t):
 val=t[:,25:].reshape(-1,6,3)
 ids=ok[cKDTree(coords(G[ok])).query(val)[1]]
 return transport(t[:,:25],np.full_like(G[ids],1.65),G[ids]),ids
def evaluate(z,I,k=13,mu=1.,beta=1.,it=4):
 a=cp.ascontiguousarray(cp.asarray(z));g=cp.ascontiguousarray(cp.asarray(G[I])) if I is not None else cp.zeros(1)
 y=optical(a,g,k,False,mu,beta,it)[:,0]
 return cp.linalg.norm(y[:,:-41],axis=1).get()*1e3,cp.linalg.norm(y[:,-41:],axis=1).get()*1e3
def optimize_gpu(z,I,stages,fix=None,ordinary=True,verbose=False):
 B,dim=z.shape;free=dim==43
 g=cp.asarray(G[I]) if not free else cp.zeros(1)
 x=cp.ascontiguousarray(cp.asarray(z))
 eye=cp.diag(cp.asarray([1.]*12+[.08]*12+[1.]+([.55]*18 if free else [])))
 if free:
  if fix is None:fix=np.zeros((B,6),bool)
  fixed=cp.asarray(fix)
  freeze=fixed.repeat(3,axis=1)
  h=coords(G[regular if ordinary else ok])
  eq=cp.asarray(ConvexHull(h).equations)
  normals=eq[:,:3].copy()
  q=cp.asarray(h);q2=(q*q).sum(1)
  products=(normals[:,:,None]*normals[:,None,:]).reshape(-1,9)
  ix=cp.arange(25,43).reshape(6,3)
 def penalty(t,jac):
  a=t[:,25:].reshape(B*6,3)
  v=cp.maximum(a@normals.T+eq[:,3],0.)*(~fixed.reshape(-1,1))
  cost=coef**2*cp.sum(v*v,axis=1)
  if mu2:
   dist=q2-2*a@q.T
   if sigma>0.:
    d2=dist+cp.sum(a*a,axis=1)[:,None]
    near=cp.min(d2,axis=1)
    weight=cp.exp((near[:,None]-d2)/twovar)
    mass=cp.sum(weight,axis=1)
    cost+=mu2**2*(near+twovar*(logsize-cp.log(mass)))*(~fixed.ravel())
    if jac:diff=(a-weight@q/mass[:,None])*(~fixed.reshape(-1,1))
   else:
    j=cp.argmin(dist,axis=1)
    diff=(a-q[j])*(~fixed.reshape(-1,1))
    cost+=mu2**2*cp.sum(diff*diff,axis=1)
  if jac:
   grad=coef**2*(v@normals)
   hess=coef**2*((v>0.).astype(cp.float64)@products).reshape(B,6,3,3)
   if mu2:
    grad+=mu2**2*diff
    hess+=mu2**2*cp.eye(3)
   return cost.reshape(B,6).sum(1),grad.reshape(B,18),hess
  return cost.reshape(B,6).sum(1)
 for k,mu,steps,beta,it,*coeff in stages:
  lam=cp.full(B,2e-8)
  coef,mu2=coeff[:2] if coeff else (.003,0.)
  sigma=coeff[2] if len(coeff)>2 else 0.
  if sigma>0.:twovar=2*sigma**2;logsize=np.log(len(q))
  for l in range(steps):
   pace(cp)
   y=optical(x,g,k,True,mu,beta,it)
   f=y[:,:1];J=y[:,1:]
   if free:J[:,25:,:]*=~freeze[:,:,None]
   jT=J.transpose(0,2,1)
   H=J@jT+lam[:,None,None]*eye
   rhs=J@f.transpose(0,2,1)
   if free:
    old,grad,hess=penalty(x,True)
    H[:,ix[:,:,None],ix[:,None,:]]+=hess
    rhs[:,25:,0]+=grad
   dx=cp.linalg.solve(H,rhs).reshape(B,dim)
   trial=x-dx
   new=optical(trial,g,k,False,mu,beta,it)
   before=(f*f).sum(axis=(1,2));after=(new*new).sum(axis=(1,2))
   if free:before+=old;after+=penalty(trial,False)
   take=after<before
   x=cp.where(take[:,None],trial,x)
   lam=cp.clip(lam*cp.where(take,.5,5.),1.e-15,.1)
  cost=cp.sqrt(cp.where(take,after,before)).get()*1000
  if verbose:print('step',k,mu,beta,mu2,steps,np.round(np.nanquantile(cost,[0,.01,.1,.5]),6))
 return x.get(),cost
def keep(z,I,label,k=13):
 v,r=evaluate(z,I,k);c=np.hypot(v,r)
 np.savez('models/'+label+'.npz',z=z,I=I,c=c,spot=v,penalty=r)
 for j in np.argsort(c)[:3]:
  print(label,j,round(c[j],7),round(loss(z[j],G[I[j]],14),7),[names[i]for i in I[j]])
  save('models/'+label+'_'+str(j),z[j],I[j],14)
 return c
def explore(tag,files,N):
 from prospect import assemble
 z,I=assemble(files,N,123+MODE)
 base=pack(z,I);fix=np.isin(I,rare)
 print('survey',tag,MODE,len(z))
 x,c=optimize_gpu(base,None,[(1,.004,85,.8,1,.001,0),(4,.012,85,1.,2,.002,0),(6,.075,90,1.,2,.004,0)],fix=fix,verbose=True)
 v,g=evaluate(x,None,13)
 s=np.hypot(v,.075*g)
 print('dense',np.round(np.nanquantile(s,[0,.01,.1,.5]),6))
 for j in s.argsort()[:3]:print(j,round(v[j],5),round(g[j],5),np.round(x[j,25::3],3))
 np.savez('models/'+tag+'.npz',z=z,I=I,x=x,fixed=fix,c=s,relaxed_um=v,penalty_um=g)
if __name__=='__main__':explore(sys.argv[1],sys.argv[3:],int(sys.argv[2]))
