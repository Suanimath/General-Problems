"""Breadth-first projected material tree. Nonlinear re-optimization between levels."""
from relax3 import *
def expand(x,fixed,I,allow,top):
 """Use profiled conditional covariance on all remaining interchangeable elements."""
 B=len(x);X=cp.asarray(x);fr=cp.asarray(~fixed)
 Y=optical(X,cp.zeros(1),6,True,1.,1.,3)
 Y[:,26:]*=fr.repeat(3,axis=1)[:,:,None]
 active=(Y[:,0,-41:-1]>-.00007)[:,None,:]
 Y[:,:,-41:-1]*=.03*active
 Y[:,0,-41:-1]=cp.maximum(0.,Y[:,0,-41:-1])
 Y[:,:,-1]=0.
 J=Y[:,1:];D=J@J.transpose(0,2,1)
 rhs=-(J@Y[:,:1].transpose(0,2,1))
 # Anchor regularization, to avoid extrapolation through ill-conditioned lens modes.
 reg=cp.asarray([.09]*12+[.025]*11+[.07,.15]+[1.]*18)
 Bc=cp.arange(B)
 ix=cp.arange(25,43).reshape(6,3)
 ar=cp.arange(B)[:,None]
 ord_,eq=hulldata();norm=cp.asarray(eq[:,:3])
 near=(X[:,25:].reshape(-1,3)@norm.T+cp.asarray(eq[:,3])>-.0003)&fr.reshape(-1,1)
 P=near.astype(cp.float64)@(norm[:,:,None]*norm[:,None,:]).reshape(-1,9)
 P=P.reshape(B,6,3,3)
 DD=cp.zeros((B,43,19))
 DD[:,:,:1]=rhs;DD[:,:,1:]=cp.eye(43)[:,25:]
 rec=[]
 for scale,mu in [(1.e-5,1.e-4),(4.e-5,4.e-5),(1.5e-4,0.)]:
  pace(cp)
  A=D+cp.diag((reg*scale)**2)
  A[:,ix[:,:,None],ix[:,None,:]]+=P*mu**2
  W=cp.linalg.solve(A,DD);dx=W[:,:,0];cov=W[:,:,1:]
  for j in range(6):
   subset=np.flatnonzero(~fixed[:,j]&allow[:,j])
   if not len(subset):continue
   m=cp.asarray(subset);L=slice(25+3*j,28+3*j);Q=slice(3*j,3*j+3)
   K=cov[m,:,Q];T=cp.linalg.inv(K[:,L])
   H=K@T
   aim=X[m,L]+dx[m,L]
   # rank all material records in low-rank coordinates
   d=cp.asarray(h[ord_])[None,:,:]-aim[:,None,:]
   c=cp.sum((d@T)*d,axis=2)
   rank=c.argsort(axis=1)[:,:top]
   ixp=cp.arange(len(subset))[:,None]
   pick=ord_[rank.get()]
   u=dx[m,None,:]+d[ixp,rank]@H.transpose(0,2,1)
   step=cp.max(cp.abs(u)[:,:,:25]*cp.asarray([1.]*12+[.3]*12+[1.]),axis=2)
   dX=u*cp.minimum(.975,1.25/cp.maximum(step,1.e-10))[:,:,None]
   Y1=(X[m,None,:]+dX).get()
   Y1[:,:,L]=h[pick]
   idx=np.repeat(subset,top)
   J=I[idx].copy();J[:,j]=pick.ravel()
   F=fixed[idx].copy();F[:,j]=True
   rec.append((Y1.reshape(-1,43),F,J,idx,c[ixp,rank].get().reshape(-1)))
 return tuple(map(np.concatenate,zip(*rec)))
def trim(fix,I,c,K,rank=0):
 # Retain some members of each class of pinned locations. Collapse duplicates.
 seen=set();parts={};left=[]
 for j in np.argsort(c):
  key=tuple(np.where(fix[j],I[j],-1))
  if key in seen:continue
  seen.add(key)
  l=tuple(fix[j])
  parts.setdefault(l,[]).append(j)
  left.append(j)
 quota=min(max(K//(len(parts)*3),1),48)
 keep={j for rows in parts.values() for j in rows[:quota]}
 for j in left:
  if len(keep)>=K:break
  keep.add(j)
 return np.array(sorted(keep,key=lambda j:c[j]))
def run(tag,root='hullroot',width=104,top=10,budget=2050):
 q=np.load('models/'+root+'.npz')
 X,F,I,C=q['x'],q['fixed'],q['I'],q['c']
 sel=trim(F,I,C,min(width,len(C)))
 X,F,I,C=X[sel],F[sel],I[sel],C[sel]
 depth=np.sum(~F[0])
 for d in range(depth):
  print('iteration',d,'states',len(X),'fixed',np.sum(F[0]),'best',C[0])
  assert np.all(F.sum(1)==6-depth+d)
  n=top*(3 if d==depth-1 else 1)
  Y,U,H,p,extra=expand(X,F,I,np.ones_like(F),n)
  cost=np.sqrt(np.maximum(C[p]**2+1.e6*extra,0.))
  sel=trim(U,H,cost,budget)
  Y,U,H=Y[sel],U[sel],H[sel]
  print('expanded',len(cost),'shortlist',len(sel),'cost',np.round(np.quantile(cost[sel],[0,.1,.5]),7))
  if d==depth-1:
   assert U.all()
   Z=transport(Y[:,:25],np.full_like(G[H],1.65),G[H])
   sweep(Z,H,tag,928)
   break
  Z,C=runblocks(Y,U,[(4,.022,38,2,.002),(6,.16,53,3,.009)])
  sel=trim(U,H,C,width)
  X,F,I,C=Z[sel],U[sel],H[sel],C[sel]
  np.savez('models/'+tag+'_d'+str(d)+'.npz',x=X,fixed=F,I=I,c=C)
if __name__=='__main__':run(*sys.argv[1:3],*map(int,sys.argv[3:]))

