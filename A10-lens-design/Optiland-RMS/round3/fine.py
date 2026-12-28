"""Small high precision constrained finishing step. Keep optical objective separate."""
from solve import *
from scipy.optimize import minimize
SL=ct.CDLL('./libfine.so')
SL.signedCalc.argtypes=lib.calc.argtypes
def signed(z,g,k):
 p,it=grid(k)
 y=np.empty(len(p)*30+46);a=np.empty(26)
 z=np.ascontiguousarray(z,dtype=float);g=np.ascontiguousarray(g)
 assert len(z)==26 and g.shape==(6,3) and g.dtype==z.dtype
 ret=SL.signedCalc(z.ctypes.data,g.ctypes.data,p.ctypes.data,len(p),it,y.ctypes.data,a.ctypes.data)
 if not ret:y[:-41]=1.;y[-41:]=-10.
 return y,a
def measure(z,g,k=14):
 y,a=signed(z,g,k);return np.linalg.norm(y[:-41])*1000,y[-41:-1].min(),a
def polish(x,g,k,niter,fn=signed,omit=(),emin=49.50015,emax=50.499):
 idx=np.delete(np.arange(26),[0] if MODE<6 else [0,23,*omit])
 # diagonal scaling approximates typical step size before LM rotations
 sc=np.r_[[1.]*12,[2.5]*11,1.,.5,.6][idx]
 def expand(v):
  z=x.copy();z[idx]+=v*sc
  return z
 cache={}
 def ev0(v):
  key=v.tobytes()
  if key not in cache:
   y,_=fn(expand(v),g,k)
   if len(cache)>120:cache.clear()
   cache[key]=y
  return cache[key]
 @lru_cache(1)
 def jac(key):
  v=np.frombuffer(key,dtype=float)
  h=1.e-6
  return np.column_stack([(ev0(v+t)-ev0(v-t))/(2*h) for t in np.eye(len(idx))*h])
 # Objective in microns. Linearized constraints enforced as inequalities.
 def obj(v):
  y=ev0(v)[:-41]
  return y@y*1.e6
 def grad(v):
  return (ev0(v)[:-41]@jac(v.tobytes())[:-41])*2.e6
 def cons(v):
  return ev0(v)[-41:-1]
 def gj(v):
  return jac(v.tobytes())[-41:-1]
 lb=np.r_[[.28]*12,[.95]*11,.8,.3,.99][idx]
 low=-lb.copy()
 low[-1]=(emin-x[25])/sc[-1];lb[-1]=(emax-x[25])/sc[-1]
 res=minimize(obj,np.zeros(len(idx)),jac=grad,bounds=list(zip(low,lb)),constraints=[dict(type='ineq',fun=cons,jac=gj)],method='SLSQP',options=dict(maxiter=niter,ftol=1e-13))
 t=expand(res.x)
 print(res.message,res.nit,round(res.fun**.5,8),round(cons(res.x).min(),9),round(t[25],5))
 return t
def save_sq(label,z,I):
 v,r,a=measure(z,G[I])
 json.dump(dict(ids=[names[i]for i in I],z=z[:25].tolist(),efl=float(z[25]),fno=4.07998,slot=MODE,proxy_um=v,margin=r,grid=14),open(label+'.json','w'))
def finish(src,target):
 z,I=load(src);g=G[I]
 z=np.r_[z,json.load(open(src+'.json')).get('efl',49.512)]
 print(src,'initial',measure(z,g)[:2])
 for k,n in [(7,90),(13,70),(3,35)]:
  t=polish(z,g,k,n)
  if measure(t,g)[1]>-1.e-5:z=t
 print(target,'result',measure(z,g)[:2])
 save_sq(target,z,I)
if __name__=='__main__':finish(sys.argv[1],sys.argv[2])
