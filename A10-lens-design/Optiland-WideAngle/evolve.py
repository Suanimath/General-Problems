"""Coupled index and geometry search with the bandwidth-adjusted GPU objective."""
from band import *
import search
search.optical=combined
def population(z,I,n,rng):
 count=min(60,len(z))
 seed=(rng.random(n)**2*count).astype(int)
 seed[:count]=np.arange(count)
 x=z[seed].copy();a=I[seed].copy();j=a.copy()
 for b in range(count,n):
  if rng.random()<.23:
   t=rng.integers(1,8);j[b,t:]=I[rng.integers(count),t:]
  for rep in range(rng.choice([1,1,1,2,2,3,4,6])):
   m=rng.integers(8)
   if rng.random()<.27:j[b,m]=rng.choice(ok)
   else:j[b,m]=near[j[b,m],int(rng.random()**1.5*239)+1]
  if rng.random()<.12:x[b,:16]+=np.repeat(rng.normal(size=8)*rng.uniform(.16,1.5),2)
 return transfer(x,G[a],G[j]),j
def score(z,i,k=3,mu=.16):
 y=combined(cp.asarray(z),cp.asarray(G[i]),k,it=5)[:,0]
 total=merit(y,mu).get()
 r=cp.linalg.norm(y[:,:-61],axis=1).get()*1e3
 d=y[:,-61:-53].get()/.01611
 loss=total*2*7895*.061*.5
 return loss,r,d
def evolve(src,tag,n,seed,ng):
 rng=np.random.default_rng(seed)
 p=np.load('models/'+src+'.npz')
 z=p['z'];i=p['I']
 for gen in range(ng):
  x,a=population(z,i,n,rng);t=time.monotonic()
  new=[]
  for j in range(0,n,448):
   u=x[j:j+448];b=a[j:j+448]
   v=tune(u,b,[(1,.013,44,3),(1,.065,40,3)])
   loss,r,d=score(v,b)
   new.append((v,b,loss,r,d))
  Z,I,c,r,d=map(np.concatenate,zip(*new))
  seen=set();idx=[]
  for j in np.argsort(c):
   key=tuple(I[j])
   if key not in seen:idx.append(j);seen.add(key)
   if len(idx)==216:break
  z=Z[idx];i=I[idx]
  z=tune(z,i,[(2,.14,40,3)])
  c,r,d=score(z,i)
  ix=np.argsort(c);j=ix[0]
  print('generation',gen,round(time.monotonic()-t,1),c[j],r[j],np.round(d[j],4),[names[m]for m in i[j]])
  z=z[ix];i=i[ix]
  np.savez('models/'+tag+'_resume.npz',z=z,I=i,c=c[ix])
 z=tune(z,i,[(2,.19,53,4),(3,1.,60,4)],True)
 c,r,d=score(z,i,4,.95)
 print('best',c.min(),r[c.argmin()])
 search.stats(z,i,c,tag)
if __name__=='__main__':evolve(sys.argv[1],sys.argv[2],*map(int,sys.argv[3:]))
