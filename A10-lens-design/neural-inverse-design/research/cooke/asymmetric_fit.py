from fit_free import *
def search(d,n,m,trial,seed,path):
 N=n+m
 rng=np.random.default_rng(seed)
 unpack,fun,jac=problem(d,N)
 best=np.inf;t=perf_counter()
 lo=np.r_[np.zeros(n),-np.ones(n),np.zeros(N)]
 p=path/f'mj{d}_{n}_{m}.json'
 guard=Guard(path)
 u0=np.cos(np.pi*(np.arange(m)+.5)/m)
 def grow(z):return np.r_[z[:n],np.ones(m),z[n:2*n],u0,z[2*n:]]
 free=np.r_[0:n,N:N+n,2*N:3*N]
 def f(z):return fun(grow(z))
 def J(z):return jac(grow(z))[:,free]
 for it in range(trial):
  rad=np.sqrt(rng.uniform(.01,.94,size=n));u=np.cos(np.pi*rng.uniform(.01,.99,size=n))
  w=np.r_[np.full(n,.94/n),np.full(m,.06/m)]
  x=np.r_[rad,u,w]
  res=least_squares(f,x,jac=J,bounds=(lo,1.),ftol=2.e-14,gtol=5.e-14,xtol=2.e-14,max_nfev=250,x_scale='jac')
  v=max(abs(res.fun))
  if v<best:
   r,u,w=unpack(grow(res.x))
   data=dict(d=d,n=n,i=it,err=v,radial=r*r,y=r*u,weight=w,nfev=res.nfev,seed=seed,elapsed=perf_counter()-t)
   best=v
   save(p,data)
  guard.tick(it+1,trial)
  if best<1.e-12:break
 print(d,n,m,data['i'],data['err'],'s',round(perf_counter()-t,3),flush=True)
if __name__=='__main__':
 for d,n,m,t in [(5,6,4,40),(5,6,5,20),(7,11,5,100),(7,11,6,28),(9,17,6,40)]:
  search(d,n,m,t,1917+d,BASE/"data/C19/seeds")
