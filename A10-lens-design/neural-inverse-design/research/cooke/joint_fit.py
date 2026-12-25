from fit_orbits import problem
from scipy.optimize import least_squares
from common import *
from time import perf_counter

def solve(d,n,k,trials=20):
 # n counts the interior orbits, k of which are on y=0.
 r=(d+1)//2
 h=(r+1)//2
 u=np.cos((np.arange(h)+.5)*np.pi/r)**2
 if r%2:u[-1]=0.
 tot=n+h
 unpack,fun,jac=problem(d,tot,0)
 fixed=np.r_[np.arange(n,tot),tot+np.arange(k),tot+np.arange(n,tot)].astype(int)
 z=np.zeros(3*tot);z[n:tot]=1.;z[tot+n:2*tot]=u
 free=np.setdiff1d(np.arange(3*tot),fixed)
 def fit(x):
  y=z.copy();y[free]=x
  return y
 def f(x):return fun(fit(x))
 def J(x):return jac(fit(x))[:,free]
 rng=np.random.default_rng([1650,d,n,k])
 minerr=np.inf;t=perf_counter()
 for it in range(trials):
  x0=np.r_[rng.uniform(.02,.99,n),rng.uniform(.01,.99,n-k),np.full(n,1./tot),np.full(h,.18/tot)]
  res=least_squares(f,x0,jac=J,bounds=(0.,1.),gtol=2e-14,xtol=1e-14,ftol=1e-14,max_nfev=250,x_scale='jac')
  val=max(abs(res.fun))
  if val<minerr:
   minerr=val
   s0,us,mass=unpack(fit(res.x))
   ret=dict(d=d,n=n,k=k,order=r,rays=2*n-k+r,radial=s0,t=us*s0,weight=mass,err=val,seed=[1650,d,n,k],i=it)
  if val<1.e-12:break
 print(d,n,k,ret['rays'],len(free),len(res.fun),ret['i'],round(minerr,11),round(perf_counter()-t,3),flush=True)
 save(BASE/f'data/C16/seeds/r{d}-{n}-{k}.json',ret)

if __name__=='__main__':
 guard=Guard(BASE/'data/C16/seeds')
 for i,args in enumerate([(7,7,2),(9,10,3)]):
  solve(*args,trials=18)
  guard.tick(i+1,2,True)
