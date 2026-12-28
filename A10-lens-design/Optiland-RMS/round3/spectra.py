"""Profile the optical residual over geometry, then exhaust whole-catalog pair changes."""
from island import *
from itertools import combinations
def profile(z,I,lam=2e-6,mu=.035,k=7):
 x=pack(z[None],I[None])
 y=optical(cp.asarray(x),cp.zeros(1),k,True,mu,1.,3)[0].get().T
 A=y[:,1:26]
 D=np.column_stack((y[:,26:],y[:,0]))
 W=np.diag([1.]*12+[.24]*12+[1.])*lam
 H=A.T@A+W@W
 T=-np.linalg.solve(H,A.T@D)
 R=np.vstack([A@T+D,W@T])
 Q=np.linalg.qr(R,mode='r')
 return Q,T,x[0]
def exhaust(z,I,nkeep,seed=945,lam=3e-6,mu=.03):
 rng=np.random.default_rng(seed)
 Q,T,x=profile(z,I,lam,mu)
 idx=ok[np.unique(G[ok].round(7),axis=0,return_index=True)[1]]
 # Remove original element equivalents. A cut becomes a low-rank cost matrix.
 ids=[idx[np.linalg.norm(h[idx]-h[i],axis=1)>.0001] for i in I]
 V=[cp.asarray((h[j]-h[i])@Q[:,3*a:3*a+3].T)for a,(j,i)in enumerate(zip(ids,I))]
 r=cp.asarray(Q[:,-1])
 catalog=[]
 for a,b in combinations(range(6),2):
  pace(cp)
  u=V[a]+r;v=V[b]
  score=cp.sum(u*u,axis=1)[:,None]+cp.sum(v*v,axis=1)[None,:]+2*u@v.T
  take=cp.argpartition(score.ravel(),nkeep*12)[:nkeep*12]
  least=take[cp.argsort(score.ravel()[take])].get()
  s=np.r_[least[:nkeep//2],rng.choice(least[nkeep//2:],nkeep-nkeep//2,False)]
  j=np.tile(I,(nkeep,1));j[:,a]=ids[a][s//len(v)];j[:,b]=ids[b][s%len(v)]
  catalog.append(j)
 for a in range(6):
  score=cp.sum((r+V[a])**2,axis=1).get()
  j=np.tile(I,(nkeep//2,1));j[:,a]=ids[a][np.argsort(score)[:len(j)]]
  catalog.append(j)
 J=np.vstack(catalog)
 delta=np.column_stack(((h[J]-h[I]).reshape(-1,18),np.ones(len(J))))
 dz=delta@T.T
 scale=np.minimum(.93,1./np.maximum(.01,np.max(np.abs(dz),axis=1)))
 scale[::4]=0.
 X=np.tile(x,(len(J),1));X[:,:25]+=dz*scale[:,None]
 Z=transport(X[:,:25],np.full_like(G[J],1.65),G[J])
 print('profile',np.linalg.norm(Q[:,-1])*1e3,'idealized min',np.linalg.norm(delta@Q.T,axis=1).min()*1000)
 return Z,J
def probe(label,tag,nkeep=32):
 z,i=load(label)
 z=norm_z(z[None],i[None])[0]
 Z,I=exhaust(z,i,nkeep)
 Z,v=optimize_gpu(Z,I,[(4,.011,44,1.,2),(4,.08,57,1.,2),(6,.95,45,1.,3)])
 c=keep(Z,I,tag)
if __name__=='__main__':probe(sys.argv[1],sys.argv[2])
