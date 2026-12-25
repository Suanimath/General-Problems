import numpy as np
from scipy.optimize import least_squares
from scipy.special import eval_jacobi,eval_chebyt,eval_chebyu
from time import perf_counter
from common import *

def problem(d,n):
 ij=np.array([(i,j) for j in range(d+1) for i in range(d-j+1)])
 i,j=ij.T[:,:,None]
 norm=np.sqrt((2*i+j+1.)*np.where(j>0,2.,1.))
 p=np.arange(d+1)[:,None]
 def unpack(z):return z[:n],z[n:2*n],z[-n:]
 def make(z):
  r,u,w=unpack(z)
  s=2*r*r-1
  L=eval_jacobi(i,0,j,s)
  P=norm*(r**j)
  H=eval_chebyt(p,u)[j[:,0]]
  F=L*P*H
  resid=F@w;resid[0]-=1.
  du=p*eval_chebyu(np.maximum(0,p-1),u)
  dL=2*r*i.clip(max=1)*(i+j+1)*eval_jacobi(np.maximum(0,i-1),1,j+1,s)
  dr=(w*H)*(dL*P+L*norm*j*r**np.maximum(0,j-1))
  dt=(P*L*du[j[:,0]])*w
  return resid,np.column_stack([dr,dt,F])
 class Cache:
  def __init__(self):self.x=None
  def ev(self,x):
   if self.x is None or not np.array_equal(self.x,x):self.r,self.D=make(x);self.x=x.copy()
   return self.r,self.D
  def fun(self,x):return self.ev(x)[0]
  def jac(self,x):return self.ev(x)[1]
 a=Cache()
 return unpack,a.fun,a.jac
def search(d,n,trial,seed,path,guard):
 rng=np.random.default_rng(seed)
 unpack,fun,jac=problem(d,n)
 best=np.inf;t=perf_counter()
 lo=np.r_[np.zeros(n),-np.ones(n),np.zeros(n)]
 p=path/f'a{d}_{n}.json'
 if p.exists() and read(p)['err']<1.e-12:return
 for it in range(trial):
  rad=np.sqrt(rng.uniform(.05,.98,size=n))
  u=np.cos(np.pi*rng.uniform(.05,.95,size=n))
  w=np.ones(n)/n
  x=np.r_[rad,u,w]
  res=least_squares(fun,x,jac=jac,bounds=(lo,1.),ftol=2.e-14,gtol=5.e-14,xtol=2.e-14,max_nfev=200,x_scale='jac')
  v=max(abs(res.fun))
  if v<best:
   r,u,w=unpack(res.x)
   data=dict(d=d,kind='disk',n=n,i=it,err=v,radial=r*r,y=r*u,weight=w,nfev=res.nfev,seed=seed,elapsed=perf_counter()-t)
   best=v
   save(p,data)
  guard.tick(it+1,trial)
  if best<1.e-12:break
 print(d,n,data['i'],data['err'],'s',round(perf_counter()-t,3),flush=True)
if __name__=='__main__':
 path=BASE/'data/C07'/'asymfits'
 guard=Guard(path)
 for d,n,t in [(6,10,24),(7,12,100),(8,15,45),(9,18,25),(11,26,30),(13,35,14),(15,46,9),(17,57,6),(19,70,5)]:
  search(d,n,t,1100+d,path,guard)
