"""Shared parameterisation for eight thick spherical elements."""
import numpy as np,json,sys,time,os
from pathlib import Path
from functools import lru_cache
from scipy.spatial import cKDTree
catalog=json.load(open("glass.json"))
names=list(catalog);G=np.array(list(catalog.values()))
excluded=json.load(open('excluded.json'))
ok=np.array([i for i in range(len(names)) if names[i] not in excluded])
f,d,c=G.T
coords=np.array([20/d,50*(f-c)/(d-1),1350*(.3*f-d+.7*c)/(d-1)]).T
near=ok[cKDTree(coords[ok]).query(coords,k=240)[1]]
MODE=int(os.getenv('SLOT','5'))
efl=float(os.getenv('EFL','23.55'))
fnum=float(os.getenv('FNUM','3.805'))
@lru_cache(None)
def grid(k):
 nr,nt=[(2,3),(3,4),(4,5),(5,7),(6,10),(8,16),(12,24),(16,32)][k]
 r,w=np.polynomial.legendre.leggauss(nr); t=np.pi*(np.arange(nt)+.5)/nt
 return np.array([[0,0,0]]+[[np.sin(a)*np.sqrt((1+x)/2),np.cos(a)*np.sqrt((1+x)/2),v/2/nt]for x,v in zip(r,w)for a in t]+[[0,1,0],[0,-1,0],[1,0,0]])
def transfer(z,g0,g1):
 q=np.copy(z)
 a=g0[...,1];b=g1[...,1]
 q[...,:16]*=np.repeat((a-1)/(b-1),2,axis=-1)
 q[...,16:31:2]*=b/a
 return q
def physical(z,I,slot=MODE,E=efl,F=fnum,indices=None):
 A,B,C,D=1.,0.,0.,1.;c=z[:16]*.01;d=np.r_[z[16:31],0.]
 face=slot-8 if slot>=8 else -1;gap=slot*2-1 if slot<8 else -1
 r=z[31]*.1 if gap>=0 else .5
 for i in range(16):
  n=G[I[i//2],1] if indices is None else indices[i//2,1]
  p=(1-2*(i%2))*c[i]*(n-1.)
  C-=p*A;D-=p*B
  if i==face:a,b=A,B
  if i==gap:a,b=A+C*d[i]*r,B+D*d[i]*r
  A+=C*d[i]/(1 if i%2 else n);B+=D*d[i]/(1 if i%2 else n)
 d[15]=-A/C+.05*z[32];scale=-E*C
 return np.r_[c/scale,d*scale,a*E/(2*F),r,scale,a,b*scale]
def save(label,z,I,slot=MODE,E=efl,F=fnum,**kw):
 cfg=dict(ids=[names[j] for j in I],z=z.tolist(),efl=E,fno=F,slot=slot,physical=physical(z,I,slot,E,F).tolist(),**kw)
 json.dump(cfg,open('models/'+label+'.json','w'),indent=2)
def load(label):
 p=json.load(open('models/'+label+'.json'));return np.array(p['z']),np.array([names.index(m)for m in p['ids']])
def reference():
 p=json.load(open('base.json'));S=p['surfaces']
 i=[names.index(s['material_after']['catalog']+':'+s['material_after']['name']) for s in S if s['material_after']!='AIR']
 c=[100./s['radius_mm']for j,s in enumerate(S)if j!=8];d=[s['thickness_after_mm']for j,s in enumerate(S) if j!=8]
 d[7]+=S[8]['thickness_after_mm']
 return c,d,i,S[7]['thickness_after_mm']/d[7]
def initial(rng,n):
 c0,d0,i0,fr=reference()
 Z=[];I=[]
 for j in range(n):
  c=c0.copy();d=d0.copy();idx=i0.copy()
  # Insert two parallel plates in existing air gaps, preserving paraxial path length.
  slots=[(0,4),(1,4),(0,5),(1,5),(2,4),(2,5)][j%6]
  for a in slots[::-1]:
   t=2.5;h=2*a+1
   ii=i0[0] if j<6 else rng.choice(ok)
   idx.insert(a+1,ii)
   air=d[h]-t/G[ii,1];f=(.5 if j<6 else rng.uniform(.2,.8))
   d[h:h+1]=[air*f,t,air*(1-f)]
   k=0 if j<6 else rng.uniform(-3.,3.)
   c[h+1:h+1]=[k,k]
  z=np.r_[c,d[:-1],10*fr,-4.]
  v=np.array(idx)
  if j>=6:
   for m in range(rng.integers(0,8)):
    a=rng.integers(8); v[a]=near[idx[a],int(rng.random()**2*239)]
   z=transfer(z,G[idx],G[v])
   z[:16]+=np.repeat(rng.normal(size=8)*.08,2)
  Z.append(z);I.append(v)
 return np.stack(Z),np.stack(I)
