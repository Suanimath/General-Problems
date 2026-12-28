"""Parametrization, native ray trace and deterministic seeds."""
from functools import lru_cache
import ctypes as ct,json,sys,time,os
import numpy as np
catalog=json.load(open('glass.json')); names=list(catalog); G=np.array(list(catalog.values()))
exclude=json.load(open('excluded.json'))
ok=np.array([i for i,key in enumerate(names)if key not in exclude])
unique=ok[np.unique(G[ok].round(11),axis=0,return_index=True)[1]]
N=G[:,1];V=(N-1)/(G[:,0]-G[:,2]);S=(N-G[:,2])/(G[:,0]-G[:,2])
NC=17
@lru_cache(None)
def grid(k):
 nr,nt,it=[(2,4,1),(3,5,3),(4,6,6),(6,10,10),(10,16,16),(16,32,24),(5,6,3),(3,4,1),(3,4,2),(4,5,4),(5,8,7),(6,12,14),(2,3,1),(2,3,0),(8,10,12)][k]
 x,w=np.polynomial.legendre.leggauss(nr)
 t=(np.arange(nt)+.5)*np.pi/nt
 return np.array([[0.,0.,0.]]+[[np.sqrt((1+r)/2)*np.sin(a),np.sqrt((1+r)/2)*np.cos(a),p/(2*nt)]for r,p in zip(x,w)for a in t]+[[0.,1.,0.],[0.,-1.,0.]]),it
@lru_cache(None)
def lib():
 h=ct.CDLL('./model.so');h.calc.argtypes=[ct.c_void_p]*3+[ct.c_int]*3+[ct.c_void_p]*2+[ct.c_double];return h
def evalcpu(z,i,slot,k=3,eps=1.e-4):
 x=np.ascontiguousarray(z,dtype=np.float64);g=np.ascontiguousarray(G[i] if np.shape(i)==(2,) else i,dtype=np.float64);p,it=grid(k)
 assert x.shape==(9,)and g.shape==(2,3)and (0<=slot<=8 or slot in (10,11,15,16))
 y=np.empty(18*len(p)+NC);a=np.zeros(16)
 n=lib().calc(x.ctypes.data,g.ctypes.data,p.ctypes.data,len(p),slot,it,y.ctypes.data,a.ctypes.data,eps)
 if n!=len(y)or not np.all(np.isfinite(y)):y[:]=1.
 return y,a
def measure(x,i,s,k=3,eps=1.e-4):
 y,a=evalcpu(x,i,s,k,eps);return np.linalg.norm(y[:-NC])*1e3,np.max(y[-NC:]),a
def save(name,z,i,s,k=4,eps=1.e-4):
 u,c,a=measure(z,i,s,k,eps)
 doc=dict(ids=[names[t]for t in i],z=z.tolist(),slot=int(s),rms_um=float(u),score=float((u/20.)**2),violation=float(c),state=a.tolist(),grid=k,eps=eps)
 json.dump(doc,open('models/'+name+'.json','w'),indent=2)
def load(name):
 q=json.load(open('models/'+name+'.json'))
 return np.array(q['z']),np.array([names.index(t) for t in q['ids']]),q['slot']
def fixture():
 z=np.array([100/61.15077480821536,-100/37.616963365139014,0.,.3,0.,.21,0.,.5,0.])
 i=np.array([names.index('SCHOTT:'+m)for m in ('N-BAK1','SF2')]);return z,i,5
if __name__=='__main__':
 z,i,s=fixture();save('public',z,i,s)
 for k in range(6):
  u,c,a=measure(z,i,s,k);print(k,u,(u/20)**2,c)
 print('state',a);print('catalog',len(ok),len(unique))
