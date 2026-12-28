"""Conditional discrete glass proposals using the projected multi-field residual.
At each discrete decision, profile over all still-flexible dispersions. All glasses
are compared by evaluating the resulting quadratic in the three spectral variables.
"""
from activepairs import *
from join_scan import transport_join
def sample_path(z,i,seed,B,prof):
 rng=np.random.default_rng(seed)
 cold=float(os.getenv('HEAT','1.'))
 Q,T,x=tangent(z,i,*prof)
 idx=ok[np.unique(G[ok].round(7),axis=0,return_index=True)[1]]
 dim=len(Q)
 Q=cp.asarray(Q)*1.e4
 hh=cp.asarray(h[idx]);base=cp.asarray(h[i])
 ar=cp.arange(B);t=cp.arange(3)
 lock=int(os.getenv('FRONT_LOCK','0'))
 random=rng.uniform(size=(B,6));random[:,:lock]+=2
 order=cp.asarray(np.argsort(random,axis=1))
 free=cp.ones((B,6));sel=cp.zeros((B,6),dtype=cp.int32)
 r=cp.tile(Q[:,-1],(B,1))
 reg=cp.asarray(np.exp(rng.uniform(np.log(.035),np.log(2.1),B)))
 heat=cp.asarray(np.exp(rng.uniform(np.log(.025),np.log(.46),B)))
 reg[::4]=.085
 even=cp.arange(B)%5
 # Each glass response is rank three. The six projected metric updates are reused.
 P=Q[:,:18].reshape(dim,6,3).transpose(1,0,2).copy()
 gram=(P@P.transpose(0,2,1)).reshape(6,-1)
 feats=cp.concatenate((hh,(hh[:,:,None]*hh[:,None,:]).reshape(-1,9)),axis=1)
 crng=cp.random.RandomState(seed)
 free[:,:lock]=0.
 for l in range(6-lock):
  pace(cp)
  col=order[:,l];m=P[col];ref=base[col];free[ar,col]=0.
  u=r-(m@ref[:,:,None])[:,:,0]
  if l==5-lock:w=m
  else:
   T0=(free@gram).reshape(-1,dim,dim)
   C=T0/(reg[:,None,None]**2)+cp.eye(dim)
   w=cp.linalg.solve(C,m)
  # r'Pr is candidate-independent. The next two terms determine the ordering.
  L=2.*cp.sum(w*u[:,:,None],axis=1)
  M=w.transpose(0,2,1)@m
  coef=cp.concatenate((L,M.reshape(B,9)),axis=1)
  cost=coef@feats.T
  tau=(cold*heat)**2*(.08+.92*(5-l)/5)
  tau=cp.where(even==0,0.,tau)
  noise=crng.gumbel(size=cost.shape)
  pick=cp.argmin(cost-noise*tau[:,None],axis=1)
  if l==0:pick[::6]=cp.asarray(rng.integers(0,len(idx),len(pick[::6])))
  sel[ar,col]=pick
  r=u+(m@hh[pick,:,None])[:,:,0]
 J=idx[sel.get()]
 J[:,:lock]=i[:lock]
 delta=np.column_stack(((h[J]-h[i]).reshape(-1,18),np.ones(B)))
 dz=delta@T.T
 fac=np.minimum(.94,1.45/np.maximum(.001,np.max(np.abs(dz),axis=1)))
 fac[::3]=0.
 X=x[:25]+dz*fac[:,None]
 Z=transport(X,np.full_like(G[J],1.65),G[J])
 return Z,J,cp.linalg.norm(r,axis=1).get()*.1
def collection(labels,seed,B=1536,K=720):
 seen=set();acc=[]
 for l,label in enumerate(labels):
  z,i=load('models/'+label)
  opts=[(2.e-6,.02,.004,5e-6),(9.e-6,.06,.018,1.6e-5),(3.e-6,.008,.006,2e-5)]
  for t,prof in enumerate(opts):
   Z,J,v=sample_path(z,i,seed+l*100+t,B,prof)
   count=0;stat=[]
   for a in v.argsort():
    key=tuple(J[a])
    if key in seen:continue
    seen.add(key);acc.append((Z[a],J[a]));stat.append(v[a]);count+=1
    if count>=K:break
   print(label,'distinct',count,'conditional score',np.round(np.quantile(stat,[0,.5,1]),6))
 Z,I=map(np.stack,zip(*acc))
 return Z,I
if __name__=='__main__':
 Z,J=collection(sys.argv[2:],int(os.getenv("PATH_SEED","81229")),int(os.getenv("PATH_TRIALS","1536")),int(os.getenv("PATH_KEEP","720")))
 solve_designs(Z,J,sys.argv[1],1280)
