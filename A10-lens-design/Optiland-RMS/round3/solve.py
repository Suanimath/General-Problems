import os
MODE=int(os.getenv("SLOT",3))
assert 0<=MODE<=17
import numpy as np,ctypes as ct,json,sys,time
from scipy.optimize import least_squares
from functools import lru_cache
lib=ct.CDLL('./trace.so')
for f in [lib.calc,lib.jac]:f.argtypes=[ct.c_void_p]*3+[ct.c_int]*2+[ct.c_void_p]*2
catalog=json.load(open('glass.json'))
names=list(catalog); G=np.array(list(catalog.values()))
@lru_cache(None)
def grid(k):
 nr,nt,it=[(2,4,0),(2,5,1),(3,7,3),(5,12,7),(4,4,2),(3,4,2),(4,5,4),(5,6,4),(7,20,10),(4,4,0),(4,4,1),(4,4,3),(4,4,5),(6,8,5),(10,24,12)][k]
 r,w=np.polynomial.legendre.leggauss(nr)
 t=np.pi*(np.arange(nt)+.5)/nt
 return np.array([[0,0,0]]+[[np.sin(a)*np.sqrt((1+x)/2),np.cos(a)*np.sqrt((1+x)/2),v/2/nt]for x,v in zip(r,w)for a in t]+[[0,1,0],[0,-1,0]]),it+100*MODE
def ev(z,g,k=1,jac=False):
 p,it=grid(k); m=30*len(p)+46
 v=np.zeros((26 if jac else 1,m)); info=np.empty(26)
 x=np.ascontiguousarray(z,dtype=np.float64); g=np.ascontiguousarray(g,dtype=np.float64)
 assert x.shape==(25,) and g.shape==(6,3)
 ok=(lib.jac if jac else lib.calc)(x.ctypes.data,g.ctypes.data,p.ctypes.data,len(p),it,v.ctypes.data,info.ctypes.data)
 if not jac and not ok:v.fill(10)
 return v[1:].T if jac else (v[0],info)
def fit(z,g,k=1,n=60):
 def fun(x):return ev(x,g,k)[0]
 return least_squares(fun,z,jac=lambda x:ev(x,g,k,True),method='lm',max_nfev=n,x_scale='jac',ftol=1e-10).x
def loss(z,g,k=1):
 y=ev(z,g,k)[0];return np.linalg.norm(y)*1000
def save(label,z,ids,k=2):
 g=G[ids];score=loss(z,g,k)
 if score<100:
  json.dump(dict(ids=[names[i]for i in ids],z=z.tolist(),proxy_um=score,grid=k,slot=MODE),open(label+'.json','w'))
def load(label):
 from pathlib import Path
 file=Path(label+".json")
 if not file.exists():file=Path("..")/file
 if not file.exists():file=Path("../starts")/Path(label+".json")
 x=json.loads(file.read_bytes());return np.array(x['z']),np.array([names.index(t)for t in x['ids']])
def initial(rng):
 pos=['N-LAK22','N-LAK33A','N-LAK9','N-LAK14','N-LAK34','N-FK51A','N-SK16']
 neg=['F2','N-SF5','N-SF10','N-SF1','N-SF4']
 ids=np.array([names.index('SCHOTT:'+rng.choice(neg if j in (2,3)else pos))for j in range(6)])
 c=np.array([3.6,1.2,2.8,.4,-1.,2.9,-2.5,1.,.4,-2.1,-1.,-3.6])
 bend=rng.normal(0,.8,6)
 c+=np.repeat(bend,2)
 return np.r_[c,[4,1,4,3,2.5,4,2.5,3,4,1,4,5,0]],ids
if __name__=='__main__':
 rng=np.random.default_rng(783)
 for i in range(int(sys.argv[1])):
  z,ids=initial(rng);g=G[ids]
  if loss(z,g,0)>5000:continue
  z=fit(z,g,0,85)
  if loss(z,g,0)<12:
   z=fit(z,g,1,90)
   print(i,loss(z,g,2),flush=True)
   save('seed%03d'%i,z,ids)
