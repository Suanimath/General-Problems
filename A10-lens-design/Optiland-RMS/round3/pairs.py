"""Paired nonlinear catalog responses and shared-index cost, equal search budgets."""
from transfer import *
from itertools import combinations
def pairings(js):
 if not js:
  yield []
  return
 i=js[0]
 for j in js[1:]:
  for sub in pairings([t for t in js[1:] if t!=j]):
   yield [(i,j)]+sub
pairs=list(pairings(list(range(6))))
assert len(pairs)==15
def norm_z(Z,I):
 t=np.ones(len(Z));p=np.zeros(len(Z))
 for i in range(12):
  n=G[I[:,i//2],1]
  p-=(-1 if i%2 else 1)*(n-1)*Z[:,i]*.01*t
  if i<11:t+=p*Z[:,i+12]/(1 if i%2 else n)
 s=np.maximum(.01,-(49.512 if MODE else 49.56)*p)
 z=Z.copy()
 z[:,:12]/=s[:,None];z[:,12:23]*=s[:,None];z[:,24]*=s
 return z
def invcoords(y):
 a,b,d=(y/[20.,50.,1350.]).T
 nd=1/a
 return np.column_stack((nd+(nd-1)*(d+.7*b),nd,nd+(nd-1)*(d-.3*b)))
def options(z,I,K=12,seed=1):
 g=G[I];q=h[I]
 r=ev(z,g,4)[0];A=ev(z,g,4,True)
 C=[]
 for e in np.eye(18):
  v=invcoords(q+e.reshape(6,3)*1.e-6)
  C.append((ev(transport(z,g,v),v,4)[0]-r)*1.e6)
 D=np.column_stack((*C,r));D[-41:]*=.035;A[-41:]*=.035
 W=np.diag([1.]*12+[.13]*11+[.08,1.])
 T=-np.linalg.solve(A.T@A+2.5e-11*W,A.T@D)
 Q=np.linalg.qr(np.vstack((D+A@T,np.sqrt(2.5e-11*W)@T)),mode='r')
 J=Q[:,:-1];rng=np.random.default_rng(seed)
 chose=[];w=[]
 for l in range(6):
  B=np.delete(J,slice(3*l,3*l+3),axis=1)
  val=h[ok]-q[l]
  rr=Q[:,-1]+val@J[:,3*l:3*l+3].T
  qq=(val*val).sum(1)
  metrics=[qq]
  for tau in (1.5e-4,4e-5,1.1e-5):
   P=np.eye(len(Q))-B@np.linalg.solve(B.T@B+tau**2*np.eye(15),B.T)
   metrics.append(np.sum((rr@P)*rr,axis=1)+tau**2*qq)
  # Always keep the reference, then interleave conditioned, near and exploratory.
  order=[np.argsort(m) for m in metrics];ids=[I[l]]
  visited={tuple(h[I[l]].round(7))}
  for j in range(K-1):
   k=j%4; ranks=order[k]
   skip=0 if j<4 else rng.integers(int(1+3*j))
   for a in ranks[skip:]:
    key=tuple(h[ok[a]].round(7))
    if key not in visited:
     ids.append(ok[a]);visited.add(key);break
  chose.append(ids)
  w.append((h[ids]-q[l])@J[:,3*l:3*l+3].T)
 w=np.array(w)
 m=w-w.mean(1,keepdims=True)
 V=np.linalg.svd(m.reshape(-1,19),full_matrices=False)[2]
 bits=np.log2(1+np.std(m@V.T,axis=1)/1e-5)
 def price(part):
  low,mid,top=np.sort(np.max(bits[np.asarray(part)],axis=1),axis=0)
  return np.sum(mid+.5*low)
 prices=np.array([price(p)for p in pairs])
 return np.array(chose),prices
def makebatch(z,I,cat,part):
 k=cat.shape[1];jj,kk=np.indices((k,k)).reshape(2,-1)
 cases=np.tile(I,(3,k*k,1))
 for b,(l,r) in enumerate(part):
  cases[b,:,l]=cat[l,jj];cases[b,:,r]=cat[r,kk]
 ids=cases.reshape(-1,6)
 return transport(np.tile(z,(len(ids),1)),G[I],G[ids]),ids
def gpu_eval(z,I,k=4):
 p,it=grid(k);n=len(p);B=len(z)
 y=cp.empty((B,n*30+46),dtype=cp.float64)
 resid(((B+63)//64,),(64,),(cp.asarray(z),cp.asarray(G[I]),cp.asarray(p),np.int32(n),np.int32(it),y,np.int32(1),np.int32(B),np.float64(1.)))
 return y
def combine(z,I,part,keep):
 # Three learned paired response fields. The 3-way cost tensor is a sum of
 # self energies and 3 pairwise inner products. Evaluate the full Cartesian product.
 k=len(I)//3;alpha=.04
 z=norm_z(z,I)
 y=gpu_eval(z,I).reshape(3,k,-1)
 y[:,:,-41:]*=alpha
 Z=z.reshape(3,k,-1)
 dz=Z-Z[:,:1]
 y=cp.concatenate([y,cp.asarray(dz*np.array([1.]*12+[.3]*12+[1.])*3e-6)],axis=2)
 a,b,c=y-2/3*y[:,:1]
 u=cp.sum(a*a,axis=1)[:,None]+cp.sum(b*b,axis=1)[None,:]+2*a@b.T
 v=2*a@c.T+cp.sum(c*c,axis=1)[None,:];w=2*b@c.T
 e=u[:,:,None]+v[:,None,:]+w[None,:,:]
 e=cp.where(cp.isfinite(e),e,cp.inf)
 # Keep full-tensor minima, with deterministic row-major indexing.
 take=cp.argpartition(e.ravel(),keep)[:keep]
 take=take[cp.argsort(e.ravel()[take])].get()
 indices=np.array(np.unravel_index(take,(k,k,k)))
 out=Z[0,0]+sum(dz[j,i] for j,i in enumerate(indices))
 ids=np.zeros((keep,6),int)
 for j,side in enumerate(part):
  ids[:,side]=I.reshape(3,k,6)[j,indices[j]][:,side]
 return out,ids
def run(labels,K,keep,label):
 bank=[];arms=[]
 for j,f in enumerate(labels):
  z,I=load(f);z=norm_z(z[None],I[None])[0]
  cat,prices=options(z,I,K,j+325)
  print('anchor',f,prices[0],prices.min(),pairs[prices.argmin()])
  for part in [pairs[0],pairs[prices.argmin()]]:
   a,b=makebatch(z,I,cat,part)
   bank.append((a,b));arms.append(part)
 batch=[]
 for start in range(0,len(bank),2):
  Z,J=map(np.vstack,zip(*bank[start:start+2]))
  Z,_=optimize(Z,J,[(4,.035,22)])
  for p,z,i in zip(arms[start:start+2],np.split(Z,2),np.split(J,2)):
   batch.append(combine(z,i,p,keep))
 z,I=map(np.vstack,zip(*batch))
 z,c=optimize(z,I,[(4,.02,55),(4,.1,50),(6,1.,50)])
 cost=cp.linalg.norm(gpu_eval(z,I,13),axis=1).get()*1000
 print('per pair',np.nanmin(cost.reshape(len(labels),2,keep),axis=2))
 record(z,I,cost,label)
if __name__=='__main__':run(sys.argv[2:],12,64,sys.argv[1])
