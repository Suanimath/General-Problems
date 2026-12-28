"""Gaussian conditional search and discrete pair exchange in the glass catalog."""
from glassflow import *
from itertools import combinations
unique=ok[np.unique(G[ok].round(8),axis=0,return_index=True)[1]]
def tangent(z,i,lam,mu,slack,reg,k=3):
 x=pack(z[None],i[None])
 y=combined(cp.asarray(x),cp.zeros(1),k,True,1.,1.,4)[0].get().T.copy()
 p=y[-53:-1];p[p[:,0]<-slack*.05]=0.;p*=mu;y[-1]=0.
 A=y[:,1:34];D=np.column_stack((y[:,34:],y[:,0]))
 W=np.diag([1.]*16+[.24]*16+[1.])*lam
 T=-np.linalg.solve(A.T@A+W@W,A.T@D)
 R=np.vstack([A@T+D,W@T,np.diag([reg]*24+[0.])])
 Q=np.linalg.qr(R,mode='r')
 return Q,T,x[0]
def generate(z,i,L,prof,seed,conditional):
 rng=np.random.default_rng(seed)
 Q,T,x=tangent(z,i,*prof);Q=cp.asarray(Q)*1.e4
 h=cp.asarray(coords[unique]);base=cp.asarray(coords[i]);dim=len(Q)
 P=Q[:,:24].reshape(dim,8,3).transpose(1,0,2).copy()
 r=Q[:,-1]
 if not conditional:
  sets=[]
  W=(h[None,:,:]-base[:,None,:])@P.transpose(0,2,1)
  same=cp.linalg.norm(h[None,:,:]-base[:,None,:],axis=2)<1.e-6
  W[same]=1.e3
  for a,b in combinations(range(8),2):
   pace(cp);u=W[a]+r;v=W[b]
   s=cp.sum(u*u,axis=1)[:,None]+cp.sum(v*v,axis=1)[None,:]+2*u@v.T
   top=cp.argpartition(s.ravel(),L*10)[:L*10];best=top[cp.argsort(s.ravel()[top])].get()
   pick=np.r_[best[:L//2],rng.choice(best[L//2:],L-L//2,False)]
   w=np.tile(i,(L,1));w[:,a]=unique[pick//len(v)];w[:,b]=unique[pick%len(v)]
   sets.append(w)
  J=np.vstack(sets)
 else:
  B=L;ar=cp.arange(B)
  order=cp.asarray(np.argsort(rng.random((B,8)),axis=1))
  gram=(P@P.transpose(0,2,1)).reshape(8,-1)
  features=cp.concatenate([h,(h[:,:,None]*h[:,None,:]).reshape(-1,9)],axis=1)
  reg=cp.asarray(np.exp(rng.uniform(np.log(.05),np.log(3.2),B)))
  temp=cp.asarray(np.exp(rng.uniform(np.log(.05),np.log(.8),B)))
  free=cp.ones((B,8));out=cp.zeros((B,8),dtype=cp.int32)
  crng=cp.random.RandomState(seed);d=cp.tile(r,(B,1))
  for j in range(8):
   pace(cp);col=order[:,j];m=P[col];ref=base[col];free[ar,col]=0.
   u=d-(m@ref[:,:,None])[:,:,0]
   if j==7:K=m
   else:
    H=(free@gram).reshape(-1,dim,dim)
    K=cp.linalg.solve(H/(reg[:,None,None]**2)+cp.eye(dim),m)
   L0=2.*cp.sum(K*u[:,:,None],axis=1)
   M=K.transpose(0,2,1)@m
   cost=cp.concatenate([L0,M.reshape(B,9)],axis=1)@features.T
   tau=temp**2*(.04+.96*(7-j)/7);tau[::6]=0.
   pick=cp.argmin(cost-tau[:,None]*crng.gumbel(size=cost.shape),axis=1)
   if j==0:pick[::5]=cp.asarray(rng.integers(0,len(h),len(pick[::5])))
   out[ar,col]=pick;d=u+(m@h[pick,:,None])[:,:,0]
  J=unique[out.get()]
 delta=np.column_stack(((coords[J]-coords[i]).reshape(-1,24),np.ones(len(J))))
 dz=delta@T.T;scale=np.minimum(.95,1.8/np.maximum(np.max(abs(dz),axis=1),.01));scale[::5]=0.
 Z=transfer(x[:33]+dz*scale[:,None],np.full_like(G[J],1.65),G[J])
 return Z,J,np.linalg.norm(delta@Q.get().T,axis=1)
def batch(src,tag,N,seed):
 z,i=load(src);seen=set();bank=[]
 for j,prof in enumerate([(3.e-6,.04,.004,1.e-5),(1.1e-5,.09,.012,1.5e-5),(1.e-6,.008,.004,1.5e-6)]):
  for mode in [0,1]:
   Z,J,c=generate(z,i,3*N if mode else N//12,prof,seed+j*2+mode,mode)
   take=0
   for k in np.argsort(c):
    key=tuple(J[k])
    if key not in seen:bank.append((Z[k],J[k]));seen.add(key);take+=1
    if take>=N:break
   print('group',j,mode,take,np.min(c))
 Z,J=map(np.stack,zip(*bank))
 search.stage(Z,J,tag,[(1,.014,33,3),(1,.065,28,3)],420)
if __name__=='__main__':batch(sys.argv[1],sys.argv[2],*map(int,sys.argv[3:]))
