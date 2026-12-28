"""Field-resolved catalog pair search after profiling active mechanical equalities.
Anchors can be remote in d-line index because geometry is transported analytically.
"""
from lattice import *
def tangent(z,i,lam,mu,slack,reg,k=7):
 x=pack(z[None],i[None])
 y=optical(cp.asarray(x),cp.zeros(1),k,True,1.,1.,3)[0].get().T.copy()
 p=y[-41:-1]
 active=np.flatnonzero(p[:,0]>=-slack*.05)
 p[p[:,0]<-slack*.05]=0.
 p*=mu
 y[-1]=0.
 A=y[:,1:26];D=np.column_stack((y[:,26:],y[:,0]))
 W=np.diag([1.]*12+[.24]*12+[1.])*lam
 T=-np.linalg.solve(A.T@A+W@W,A.T@D)
 R=np.vstack([A@T+D,W@T,np.diag([reg]*18+[0.])])
 Q=np.linalg.qr(R,mode='r')
 print('cut',lam,mu,slack,reg,active,'anchor',round(1000*np.linalg.norm(Q[:,-1]),6))
 return Q,T,x[0]
def pairset(z,i,N,opt,seed):
 rng=np.random.default_rng(seed)
 Q,T,x=tangent(z,i,*opt)
 idx=ok[np.unique(G[ok].round(7),axis=0,return_index=True)[1]]
 ids=[idx[np.linalg.norm(h[idx]-h[l],axis=1)>.00001]for l in i]
 V=[cp.asarray((h[j]-h[l])@Q[:,3*a:3*a+3].T)for a,(j,l)in enumerate(zip(ids,i))]
 r=cp.asarray(Q[:,-1])
 sets=[];count=0
 for a,b in combinations(range(6),2):
  pace(cp)
  u=V[a]+r;v=V[b]
  s=cp.sum(u*u,axis=1)[:,None]+cp.sum(v*v,axis=1)[None,:]+2*u@v.T
  count+=s.size
  take=cp.argpartition(s.ravel(),N*12)[:N*12]
  least=take[cp.argsort(s.ravel()[take])].get()
  pick=np.r_[least[:N*2//3],rng.choice(least[N*2//3:],N-N*2//3,False)]
  j=np.tile(i,(N,1));j[:,a]=ids[a][pick//len(v)];j[:,b]=ids[b][pick%len(v)]
  sets.append(j)
 J=np.vstack(sets)
 delta=np.column_stack(((h[J]-h[i]).reshape(-1,18),np.ones(len(J))))
 dz=delta@T.T
 scale=np.minimum(.93,1.2/np.maximum(.01,np.max(np.abs(dz),axis=1)))
 scale[::4]=0.
 Z=transport(x[:25]+dz*scale[:,None],np.full_like(G[J],1.65),G[J])
 print('predictions',count,'best local',round(np.linalg.norm(delta@Q.T,axis=1).min()*1000,7))
 return Z,J
def run(tag,src,size):
 z,i=load('models/'+src)
 a=[];seen=set()
 for n,opt in enumerate([(2e-6,.045,.002,1e-5),(2e-5,.1,.03,4e-5),(5.e-6,.005,.008,2.5e-5),(1.e-6,.15,.001,1e-6),(3e-6,.045,.015,5e-6)]):
  Z,J=pairset(z,i,size,opt,567+n)
  for zz,j in zip(Z,J):
   if tuple(j) not in seen:a.append((zz,j));seen.add(tuple(j))
 Z,J=map(np.stack,zip(*a))
 solve_designs(Z,J,tag,subset=1280)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
