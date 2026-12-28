"""Tensor interpolation over the sampled autocorrelation overlap.

For a pixel lag k, pull its exact overlapping lattice back to a rectangle
via t=acos(|x|+k/(N-1)), z=y/sin(t). Compute the cardinal polynomial weights
on that lattice. Upper and lower lags are interpolated as complex OTFs.
"""
from functools import lru_cache
import numpy as np
from numpy.polynomial.legendre import leggauss,legvander
@lru_cache(128)
def geometry(N,j):
 h=j/(N-1)
 s=np.linspace(-1.,1.,N)
 mask=s[:,None]**2+s[None,:]**2<=1.
 idx,l=np.where(mask[:-j]&mask[j:])
 t=np.arccos(np.clip(abs(s[idx]+h)+h,0.,1.))
 y=s[l]/np.sin(t)
 return h,2*t/np.arccos(h)-1.,y,float(mask.sum())
@lru_cache(256)
def weights(N,j,direction,n,m):
 h,t,y,count=geometry(N,j)
 if direction==0:y=2.*abs(y)-1.
 a,b=leggauss(n)[0],leggauss(m)[0]
 z=legvander(t,n-1).T@legvander(y,m-1)/(2.*count)
 psi=np.linalg.solve(legvander(a,n-1).T,z)
 w=np.linalg.solve(legvander(b,m-1).T,psi.T).T
 if np.any(w<0.):
  # Keep positive quadrature weights for the sum-of-squares decomposition.
  # Tiny empty rim bins can lead to a negative cardinal weight.
  w=np.maximum(w,1.e-16);w*=z[0,0]/w.sum()
 T=.5*(a+1)*np.arccos(h)
 z=.5*(b+1) if direction==0 else b
 s=np.cos(T)[:,None]-h+np.zeros(m)
 cross=np.sin(T)[:,None]*z
 u=np.r_[s.ravel(),-s.ravel()]
 v=np.tile(cross.ravel(),2)
 along=np.vstack([u-h,u+h]);across=np.array([v,v])
 xy=(across,along)if direction==0 else (along,across)
 return *xy,np.tile(w.ravel(),2)
def compressed(f,N,n,m):
 shape=f.shape+(2,4*n*m)
 px=np.empty(shape);py=np.empty(shape);w=np.empty(f.shape+(4*n*m,));dw=np.empty_like(w)
 for idx in np.ndindex(f.shape):
  f0=f[idx]*(N-1);j=int(f0);frac=f0-j
  for offset in range(2):
   x,y,t=weights(N,j+offset,idx[2],n,m)
   a=2*n*m*offset;b=a+2*n*m
   px[idx][:,a:b]=x;py[idx][:,a:b]=y
   w[idx][a:b]=t*(frac if offset else 1.-frac)
   dw[idx][a:b]=t*((N-1) if offset else (1.-N))
 return px,py,w,dw
if __name__=='__main__':
 from optimize import prepare
 import sys,os
 task,x=prepare(sys.argv[1])
 os.environ['WIDE_DISCRETE']='256'
 for n,m in [(4,5),(5,6),(6,7),(7,9),(8,10)]:
  r,g,M=task.evaluate(x,n,m)
  print(n,m,np.mean((1-M.v)**2),M.v.T)
