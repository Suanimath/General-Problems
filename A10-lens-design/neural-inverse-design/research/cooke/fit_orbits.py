"""Constructive search for disk cubatures using orthogonal polynomials on the parabolic biangle."""
import numpy as np
from scipy.optimize import least_squares
from scipy.special import eval_jacobi,eval_chebyt,eval_chebyu
from time import perf_counter
from common import *
def problem(d,n,k):
 ij=np.array([(i,j) for j in range(d//2+1) for i in range(d-2*j+1)])
 i,j=ij.T[:,:,None]
 norm=np.sqrt((2*i+2*j+1.)*np.where(j>0,2.,1.))
 p=np.arange(d//2+1)[:,None]
 def unpack(z):return z[:n],np.r_[np.zeros(k),z[n:2*n-k]],z[-n:]
 def make(z):
  s,u,w=unpack(z)
  r=2*s-1
  a=2*u-1
  L=eval_jacobi(i,0,2*j,r)
  P=norm*(s**j)
  H=eval_chebyt(p,a)[j[:,0]]
  F=L*P*H
  resid=F@w
  resid[0]-=1.
  du=2*p*eval_chebyu(np.maximum(0,p-1),a)
  dL=i.clip(max=1)*(i+2*j+1)*eval_jacobi(np.maximum(0,i-1),1,2*j+1,r)
  ds=(w*H)*(dL*P+L*norm*j*s**np.maximum(0,j-1))
  dt=(P*L*du[j[:,0]])*w
  return resid,np.column_stack([ds,dt[:,k:],F])
 class Cache:
  def __init__(self):self.x=None
  def ev(self,x):
   if self.x is None or not np.array_equal(self.x,x):self.r,self.D=make(x);self.x=x.copy()
   return self.r,self.D
  def fun(self,x):return self.ev(x)[0]
  def jac(self,x):return self.ev(x)[1]
 c=Cache()
 return unpack,c.fun,c.jac

def init(d,n,k,rng,index):
 # A low-discrepancy-ish radial distribution with extra samples near the rim.
 rad=rng.uniform(.02,.98,size=n)
 u=rng.uniform(.03,.98,size=n-k)
 if index%3==1:
  rad=(1-np.cos(np.pi*(np.arange(n)+rng.uniform(.1,.9,n))/n))/2
  rad=rad**.66
  rng.shuffle(rad)
  u=(1.-np.cos(np.pi*(np.arange(n-k)+rng.uniform(.3,.9,n-k))/(n-k)))/2
  rng.shuffle(u)
 if index%3==2:
  rad=np.sin(np.pi*rng.uniform(.05,.95,n)/2)**1.1
  u=np.sin(np.pi*rng.uniform(.05,.95,n-k)/2)**2
 w=np.full(n,1/n)
 return np.r_[rad,u,w]

def search(d,n,k,trial,seed,path,guard=None):
 rng=np.random.default_rng(seed); best=np.inf
 unpack,fun,jac=problem(d,n,k)
 path=Path(path);p=path/f'o{d}_{n}-{k}.json'
 if p.exists() and read(p)['err']<1.e-12: return read(p)
 t=perf_counter()
 for it in range(trial):
  x=init(d,n,k,rng,it)
  res=least_squares(fun,x,jac=jac,bounds=(0.,1.),ftol=3.e-14,gtol=5.e-14,xtol=3.e-14,max_nfev=350,x_scale='jac')
  v=max(abs(res.fun))
  if v<best:
   s,u,w=unpack(res.x)
   data=dict(d=d,kind='disk',n=n,k=k,i=it,err=v,radial=s,t=s*u,weight=w,nfev=res.nfev,seed=seed,elapsed=perf_counter()-t)
   best=v
   save(p,data)
  if guard:guard.tick(it+1,trial)
  if best<1.e-12:break
 print(d,n,k,2*n-k,data['i'],data['err'],'s',round(perf_counter()-t,3),flush=True)
 return data

if __name__=='__main__':
 out=BASE/'data/C07'/'orthofits'
 guard=Guard(out)
 tasks=[(4,4,2,20),(6,6,2,50),(7,7,1,10),(9,11,3,60),(9,11,2,12),(11,16,5,16),(11,16,4,16),(11,15,3,40),(11,16,3,10),(13,21,6,10),(13,21,5,10),(13,21,4,15),(13,22,5,10),(15,28,8,8),(15,28,6,10),(15,29,7,10),(17,35,7,6),(19,43,9,5)]
 for d,n,k,t in tasks:
  search(d,n,k,t,3500+d*100+n*10+k,out,guard)
