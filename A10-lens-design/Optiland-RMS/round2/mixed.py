from evolve import *
from scipy.spatial import ConvexHull
code=src.replace('double *z,double *glass','double *z,double *glass').replace('double z[25],info[26];','double z[25],info[26],glass[18];').replace('if(!calc(z,G+18*row', '''
 for(int m=0;m<6;m++){
   double a=Z[43*row+25+3*m]+(idx==26+3*m?2e-7:0.);
   double b=Z[43*row+26+3*m]+(idx==27+3*m?2e-7:0.);
   double c=Z[43*row+27+3*m]+(idx==28+3*m?2e-7:0.);
   glass[3*m]=a/12+c/3000+0.70*b/80;
   glass[3*m+1]=a/12;
   glass[3*m+2]=a/12+c/3000-0.30*b/80;
 }
 if(!calc(z,glass''').replace('Z[25*row+i]','Z[43*row+i]')
fn=cp.RawKernel(code,'residual',options=('--std=c++17',))
def mixed(z,I,schedule,label="continuous"):
 h=G[ok]@U.T
 eq=cp.asarray(ConvexHull(h).equations)
 normals=eq[:,:3].copy()
 q=cp.asarray(h)
 x=cp.asarray(z) if I is None else cp.asarray(np.column_stack((z,(G[I]@U.T).reshape(-1,18))))
 B=len(x);ar=cp.arange(B)
 eye=cp.diag(cp.array([1.]*12+[.08]*12+[1.]+[.65]*18))
 def penalty(t,jac):
  a=t[:,25:].reshape(B*6,3)
  v=cp.maximum(a@normals.T+eq[:,3],0.)
  dist=(a*a).sum(1)[:,None]+(q*q).sum(1)-2*a@q.T
  j=cp.argmin(dist,axis=1)
  diff=a-q[j]
  cost=coef**2*cp.sum(v*v,axis=1)+mu2**2*cp.sum(diff*diff,axis=1)
  if jac:
   grad=coef**2*(v@normals)+mu2**2*diff
   hess=coef**2*((v>0.).astype(cp.float64)@products).reshape(B,6,3,3)+mu2**2*cp.eye(3)
   return cost.reshape(B,6).sum(1),grad.reshape(B,18),hess
  return cost.reshape(B,6).sum(1)
 products=(normals[:,:,None]*normals[:,None,:]).reshape(-1,9)
 ix=cp.arange(25,43).reshape(6,3)
 for k,mu,coef,mu2,steps,*beta in schedule:
  p,it=grid(k);it+=round((1-beta[0])*100)*10000 if beta else 0;p=cp.asarray(p);n=len(p)
  def evaluate(t,r):
   y=cp.empty((B,r,n*30+46),dtype=cp.float64)
   fn(((B*r+63)//64,),(64,),(t,q,p,np.int32(n),np.int32(it),y,np.int32(r),np.int32(B),np.float64(mu)))
   return y
  lam=cp.full(B,2e-8)
  for l in range(steps):
   pace(cp)
   y=evaluate(x,44)
   f=y[:,:1];J=(y[:,1:]-f)*5.e6
   H=J@J.transpose(0,2,1)+lam[:,None,None]*eye
   rhs=J@f.transpose(0,2,1)
   pen,grad,hess=penalty(x,True)
   H[:,ix[:,:,None],ix[:,None,:]]+=hess
   rhs[:,25:,0]+=grad
   dx=cp.linalg.solve(H,rhs).reshape(B,43)
   trial=x-dx
   new=evaluate(trial,1)
   before=(f*f).sum(axis=(1,2))+pen;after=(new*new).sum(axis=(1,2))+penalty(trial,False)
   take=after<before
   x=cp.where(take[:,None],trial,x)
   lam=cp.clip(lam*cp.where(take,.55,5.),1.e-15,.1)
  costs=cp.sqrt(cp.where(take,after,before)).get()*1000
  print('continuous',mu2,np.nanquantile(costs,[0,.1,.5]),flush=True)
  if mu2==0:np.savez(label+".npz",x=x.get(),c=costs)
 xx=x.get()
 return xx[:,:25],ok[cKDTree(h).query(xx[:,25:].reshape(B,6,3))[1]]
def pool():
 import glob
 bank=[]
 for file in sorted(glob.glob('survey*.npz')):
  d=np.load(file);z,I,c=d['z'],d['I'],d['c']
  for j in c.argsort()[:120]:
   if np.isfinite(c[j]) and loss(z[j],G[I[j]],1)<10:bank.append((z[j],I[j]))
 bank.extend([load(t)for t in ['s00','s01','s06','s10','gen19','p06','ex60']])
 return map(np.stack,zip(*bank))
def polish(z,I,key):
 z,c=optimize(z,I,[(1,.018,85),(1,.14,45),(2,.85,50)])
 print('polished',np.nanquantile(c,[0,.1,.5]),flush=True)
 np.savez(key+'.npz',z=z,I=I,c=c)
 for j in np.argsort(c)[:8]:
  if loss(z[j],G[I[j]],3)<2:save(key+str(j),z[j],I[j],3)
if __name__=='__main__':
 z,I=pool()
 z,I=mixed(z,I,[(1,.004,.001,0,115),(1,.025,.002,0,95),(1,.03,.002,.00018,60),(1,.06,.002,.001,65),(1,.12,.002,.006,60)])
 polish(z,I,'m')
