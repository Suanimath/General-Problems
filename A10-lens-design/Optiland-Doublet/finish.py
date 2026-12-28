"""Single-thread exact constraint polish, using a denser polar grid and central differences."""
from base import *
from scipy.optimize import minimize
def refine(z,i,s,k,eps,nit=90,verbose=False,track=None,focus=False,fixed_f=None):
 idx=np.delete(np.arange(9),([] if s==4 else [7])+([2,4]if 5<=s<=8 or s>=15 else []))
 if fixed_f is not None:
  z=z.copy();z[8]=fixed_f-100;idx=idx[idx!=8]
 scale=np.array([1.,1.,1.,.4,.15,.4,.25,.5,2.])[idx]
 def expand(x):
  p=z.copy();p[idx]+=scale*x
  return p
 nc=NC+int(track is not None)+int(focus)
 def physics(x):
  y,a=evalcpu(expand(x),i,s,k,eps)
  if track is not None:y=np.r_[y,(sum(a[4:8])-track)*.006]
  if focus:y=np.r_[y,a[10]*.1]
  return y
 @lru_cache(2)
 def state(key):
  x=np.frombuffer(key,dtype=float);return physics(x)
 @lru_cache(2)
 def jac(key):
  x=np.frombuffer(key,dtype=float)
  h=3.e-6
  return np.column_stack([(physics(x+v)-physics(x-v))/(2*h) for v in np.eye(len(idx))*h])
 def fun(x):
  y=state(x.tobytes())[:-nc];return y@y*1.e6
 def grad(x):return state(x.tobytes())[:-nc]@jac(x.tobytes())[:-nc]*2.e6
 sl=slice(-nc,-1 if focus else None)
 def con(x):return state(x.tobytes())[sl]*-100
 def dcon(x):return jac(x.tobytes())[sl]*-100
 eq=[dict(type='eq',fun=lambda x:state(x.tobytes())[-1]*100.,jac=lambda x:jac(x.tobytes())[-1]*100.)] if focus else []
 r=minimize(fun,np.zeros(len(idx)),jac=grad,method='SLSQP',constraints=[dict(type='ineq',fun=con,jac=dcon)]+eq,bounds=[(-4.,4.)]*len(idx),options=dict(ftol=1.e-13,maxiter=nit))
 if verbose:print(r.message,r.nit,np.sqrt(r.fun),np.min(con(r.x)))
 return expand(r.x)
def solve(z,i,s,eps=1.e-4,verbose=False,full=True):
 for k,n in [(2,80)]+([(3,35),(4,22)] if full else []):
  x=refine(z,i,s,k,eps,n,verbose)
  if measure(x,i,s,k,eps)[1]<1.e-6:z=x
 return z
def batch(src,tag,num,eps):
 q=np.load('models/'+src+'.npz');rows=[];seen=set()
 for j in np.argsort(q['c'])[:num]:
  z,i,s=[q[a][j] for a in ('z','i','s')]
  key=(*i,s,*np.round(z[:6],2))
  if key in seen:continue
  seen.add(key)
  t=solve(z,i,s,eps,full=False);u,viol,a=measure(t,i,s,3,eps)
  if viol<1.e-6:
   if not rows or u<min(r[0]for r in rows):
    print('improved',j,'rms',u,'score',(u/20)**2,'slot',s,*(names[t]for t in i),'state',np.round(a,7))
   rows.append((u,t,i,s))
 if not rows:return
 rows.sort(key=lambda t:t[0]);u,z,i,s=map(np.stack,zip(*rows));np.savez('models/'+tag+'.npz',z=z,i=i,s=s,c=u)
 for m in range(min(len(z),3)):
  x=solve(z[m],i[m],s[m],eps,verbose=m==0)
  v,c,a=measure(x,i[m],s[m],4,eps);print(tag,m,v,c,(v/20)**2,*(names[t]for t in i[m]),s[m]);save(tag+'_%d'%m,x,i[m],s[m],eps=eps)
if __name__=='__main__':batch(sys.argv[1],sys.argv[2],int(sys.argv[3]),float(sys.argv[4]))
