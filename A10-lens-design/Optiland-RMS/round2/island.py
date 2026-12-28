from fast import *
def repair(Z,I):
 J=I.copy()
 for j in range(len(J)):
  for k in range(6):
   if names[J[j,k]] in excluded:J[j,k]=nbr[J[j,k],0]
 return transport(Z,G[I],G[J]),J
def elite(z,I,v,K):
 seen=set();pool=[]
 for j in v.argsort():
  if v[j]>4 or not np.isfinite(v[j]):continue
  key=tuple(np.round(G[I[j]].ravel(),8))
  if key not in seen:pool.append(j);seen.add(key)
  if len(pool)==K:break
 return z[pool],I[pool],v[pool]
def evolve_opt(tag,Z,I,seed=2705,B=448,ng=9):
 rng=np.random.default_rng(seed);Z,I=repair(Z,I);Z=norm_z(Z,I)
 v,r=evaluate(Z,I);V=np.hypot(v,r)
 for gen in range(ng):
  parent=(rng.random(B)**2.1*len(Z)).astype(int)
  parent[:len(Z)]=np.arange(len(Z))
  z=Z[parent].copy();i=I[parent].copy()
  for j in range(len(Z),B):
   if rng.random()<.3:
    mask=rng.random(6)<.4;i[j,mask]=I[rng.integers(len(I)),mask]
   for _ in range(rng.choice([1,1,1,2,2,3])):
    l=rng.integers(6)
    if gen==0 and j<B//2:l=j%6
    catalog=nbr if rng.random()<.55 else near
    n=255 if catalog is nbr else 119
    sel=j//6 if gen==0 and j<B//2 else int(n*rng.random()**2)
    i[j,l]=catalog[i[j,l],min(n,1+sel)]
   if rng.random()<.04:i[j,rng.integers(6)]=rng.choice(ok)
  # Compare the identity, power-preserving, and full d-line transport as seeds.
  idx=rng.random(B)
  t=transport(z,G[I[parent]],G[i])
  z[idx<.8,:12]=t[idx<.8,:12];z[idx<.55,12:]=t[idx<.55,12:]
  z,c=optimize_gpu(z,i,[(4,.012,39,.85,2),(4,.07,43,1.,2),(6,.95,36,1.,3)])
  a,r=evaluate(z,i);c=np.hypot(a,r)
  Z,I,V=elite(np.vstack([Z,z]),np.vstack([I,i]),np.r_[V,c],32)
  if not len(Z):raise RuntimeError('no valid solutions')
  print('gen',gen,round(V[0],7),round(V[-1],7),[names[l]for l in I[0]])
  np.savez('models/'+tag+'.npz',z=Z,I=I,c=V)
  save('models/'+tag,Z[0],I[0],14)
 return Z,I,V
if __name__=='__main__':
 Z,I=map(np.stack,zip(*(load(s) for s in sys.argv[3:])))
 evolve_opt(sys.argv[1],Z,I,ng=int(sys.argv[2]))
