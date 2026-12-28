from solve import *
from pathlib import Path
def signature(z,I):
 nd=G[I,1]
 p=(z[:,:12:2]-z[:,1:12:2])*(nd-1)
 return np.packbits(p>=0,axis=1).ravel()
def diverse(z,I,c,N):
 nd=G[I,1];t=np.ones(len(z));p=np.zeros(len(z))
 for i in range(12):
  n=nd[:,i//2]
  p-=(-1 if i%2 else 1)*(n-1)*z[:,i]*.01*t
  if i<11:t+=p*z[:,12+i]/(1 if i%2 else n)
 s=np.clip(-49.512*p,.2,4)
 # Scale- and sign-sensitive shape distance, in curvature, reduced thickness, and power.
 q=z[:,:12]/s[:,None];t=z[:,12:23]*s[:,None]
 a=np.column_stack((q*.75,t*.32,nd*5,(q[:,::2]-q[:,1::2])*(nd-1)))
 take=[]
 dist=np.full(len(z),np.inf)
 for tol in [6.5,3.,1.,-.1]:
  for j in np.argsort(c):
   if not np.isfinite(c[j]) or c[j]>1e3 or dist[j]<tol**2:continue
   take.append(j)
   if len(take)==N:return np.array(take)
   dist=np.minimum(dist,np.sum((a-a[j])**2,axis=1))
 return np.array(take)
def inspect(p):
 d=np.load(p);z,I,c=d['z'],d['I'],d['c'];sg=signature(z,I)
 j=diverse(z,I,c,min(20,len(c)))
 print(p,len(c),len(set(sg)),len(set(sg[c<.5])),np.round(c[j[:8]],3))
 for k in j[:2]:
  print(''.join('+'if t else '-' for t in np.unpackbits(sg[k])[:6]),[names[i].split(':')[1]for i in I[k]])
if __name__=='__main__':
 for p in sys.argv[1:]:inspect(p)
