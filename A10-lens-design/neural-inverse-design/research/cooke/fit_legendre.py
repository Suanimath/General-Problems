from scipy.optimize import least_squares
from scipy.special import roots_legendre
from numpy.polynomial.legendre import leg2poly,legvander,legder
from disk import product
from time import perf_counter
import numpy as np
from model import public_nodes
from common import *
# Polynomial features of total degree d, shifted Legendre in s and y^2 coordinates.
def problem(d,kind,n,k,rim=0):
 orders=np.array([(i,j) for j in range(d//2+1) for i in range(d-2*j+1)])
 ii,jj=orders.T
 if kind=='disk': ref=product(max(10,d+1),max(12,d+2))
 else: ref=public_nodes()
 def poly(z,N):
  p=legvander(z,N)
  dx=np.zeros_like(p)
  for i in range(1,N+1):
   dx[:,i]=(2*i-1)*p[:,i-1]
   if i>1:dx[:,i]+=dx[:,i-2]
  return p.T,dx.T
 def feat(s,t,w,diff=False):
  a,b=poly(2*s-1,d);c,e=poly(2*t-1,d//2)
  F=a[ii]*c[jj]
  if not diff:return F@w
  dr=(2*w)*(b[ii]*c[jj]);dt=(2*w)*(a[ii]*e[jj])
  return F,dr,dt
 x,y,w=ref.T
 q=feat(x*x+y*y,y*y,w/w.sum())
 def unpack(z):
  p=z[:n-rim];s=np.r_[np.ones(rim),p] if rim else p
  u=np.r_[np.zeros(k),z[n-rim:2*n-rim-k]]
  return s,u,z[2*n-rim-k:]
 def fun(z):
  s,u,w=unpack(z)
  return feat(s,u*s,w)-q
 def jac(z):
  s,u,w=unpack(z)
  F,dr,dt=feat(s,u*s,w,True)
  return np.column_stack(((dr+dt*u)[:,rim:],(dt*s)[:,k:],F))
 return unpack,fun,jac
def search(d,kind,n,k,rim=0,trial=10,seed=1):
 rng=np.random.default_rng(seed)
 unpack,fun,jac=problem(d,kind,n,k,rim)
 best=np.inf;t0=perf_counter()
 for i in range(trial):
  rad=rng.uniform(.04,.98,size=n-rim)
  if kind=='public':rad=np.sqrt(rad)
  u=rng.uniform(.07,.99,size=n-k)
  x=np.r_[rad,u,np.ones(n)/n]
  res=least_squares(fun,x,jac=jac,bounds=(0.,1.),max_nfev=300,ftol=1e-14,gtol=3e-14,xtol=1e-14)
  err=max(abs(res.fun))
  if err<best:
   best=err
   s,u,w=unpack(res.x)
   data={'d':d,'kind':kind,'n':n,'k':k,'rim':rim,'i':i,'err':err,'radial':s,'t':s*u,'weight':w,'nfev':res.nfev,'seed':seed}
  if best<1.e-11:break
 print(kind,d,n,k,rim,'fev',data['nfev'],'i',data['i'],'err',round(best,12), 's',round(perf_counter()-t0,3),flush=True)
 save(BASE/'data/C07'/f'fits/{kind}{d}_{n}-{k}-{rim}.json',data)
 return data
if __name__=='__main__':
 g=Guard(BASE/'data/C07'/'fits')
 tasks=[(4,4,2,1),(5,5,2,1),(6,6,2,0),(7,8,3,1),(7,8,3,0),(7,7,1,0),(7,8,2,0),(8,10,4,0),(8,9,2,0),(9,12,5,0),(9,12,4,0),(9,11,3,0),(9,11,2,0),(9,12,3,0),(10,14,4,0),(11,16,5,0)]
 for i,args in enumerate(tasks):
  d,n,k,rim=args
  for kind in ['disk','public']:
   search(d,kind,n,k,rim,trial=6)
   g.tick(2*i+int(kind=='public')+1,2*len(tasks))
