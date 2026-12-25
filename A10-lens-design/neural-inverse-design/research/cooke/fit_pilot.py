from quadrature import *
from scipy.optimize import least_squares
from model import Model
from common import *
from itertools import product
def solve(m,n,k,ns=10,extra=[]):
 rng=np.random.default_rng(55)
 orders=np.array([(i,j) for j in range(m//2+1) for i in range(m-2*j+1)]+extra)
 r,t=orders.T
 r=r[:,None];t=t[:,None]
 def calc(s,u,p,grad):
  # u on [-1,1], with k prescribed at -1
  X=2*s-1.;Y=s*u
  F=(X**r)*(Y**t)
  if not grad: return F@p
  A=r*(X**np.maximum(0,r-1))*(Y**t)
  B=t*(X**r)*(Y**np.maximum(0,t-1))
  return np.column_stack(((2*A+u*B)*p, (s*B*p)[:,k:], F))
 x,y,w=public_nodes().T
 target=calc(x*x+y*y,2*y*y/(x*x+y*y)-1,w/18,False)
 def unpack(z):return z[:n],np.r_[[-1.]*k,z[n:2*n-k]],z[2*n-k:]
 def fun(z):return calc(*unpack(z),False)-target
 def jac(z):return calc(*unpack(z),True)
 lo=np.r_[np.zeros(n),-np.ones(n-k),np.zeros(n)]
 for i in range(ns):
  start=np.r_[rng.uniform(.1,1,n),rng.uniform(-.8,1,n-k),np.ones(n)/n]
  res=least_squares(fun,start,jac=jac,bounds=(lo,1.),ftol=1.e-14,gtol=2e-14,xtol=1.e-14,max_nfev=500)
  val=max(abs(fun(res.x)))
  if val<1.e-9:
   s,u,p=unpack(res.x)
   print(m,n,k,extra,i,res.nfev, val,'nodes',s,u,p,flush=True);return s,u,p
 print('no',m,n,k,extra)
if __name__=='__main__':
 for vals in [(5,5,2),(5,5,2,12,[(0,3)]),(5,5,1),(6,6,2),(6,6,1),(6,7,3),(7,8,3),(7,8,2),(8,10,4)]:
  solve(*vals)
