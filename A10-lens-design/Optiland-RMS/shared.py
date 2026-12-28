"""Approximate a six-index cost tensor with a geometrically priced bipartition."""
from project import *
from itertools import combinations
adaptive="adaptive" in sys.argv
def search(x):
 z=x[:25];q=x[25:].reshape(6,3);g=q@np.linalg.inv(U.T)
 y=ev(z,g,4)[0];A=ev(z,g,4,True)
 C=np.column_stack([(ev(z,g+e.reshape(6,3)*1e-7,4)[0]-y)*1e7 for e in np.eye(18)])
 D=np.column_stack((C,y))
 D[-41:]*=.025; A[-41:]*=.025
 W=np.diag([1.]*12+[.18]*12+[1.])
 T=-np.linalg.solve(A.T@A+2e-10*W,A.T@D)
 Q=np.linalg.qr(np.vstack((D+A@T,np.sqrt(2e-10)*np.sqrt(W)@T)),mode='r')
 K=24
 cat=ok[cKDTree(H[ok]).query(q,k=K)[1]]
 v=np.array([(G[cat[j]]-g[j])@Q[:,3*j:3*j+3].T for j in range(6)])
 centered=v-v.mean(1,keepdims=True)
 V=np.linalg.svd(centered.reshape(-1,19),full_matrices=False)[2]
 amp=np.std(centered@V.T,axis=1)
 # Two sites separated by unit distance. A shared mode pays once if cut.
 active=amp>=.23*amp.max(0)
 bits=np.log2(1+np.linalg.norm(amp,axis=0)/1.e-5)
 def price(s):
  left,right=s
  return bits[active[left].any(0)&active[right].any(0)].sum()
 parts=[([0,*a],sorted(set(range(1,6))-set(a))) for a in combinations(range(1,6),2)]
 grid3=np.indices((K,K,K)).reshape(3,-1).T
 def block(side):
  h=v[side,grid3].sum(1)
  pick=np.argsort(np.linalg.norm(h+Q[:,-1]/2,axis=1))[:768]
  if adaptive and whiten:
   other=sorted(set(range(6))-set(side))
   mu=v[other].mean(1).sum(0)
   B=centered[other].reshape(-1,19)
   L=np.linalg.cholesky(B.T@B/K+np.eye(19)*1.e-8)
   score=np.linalg.norm(np.linalg.solve(L,(h+Q[:,-1]+mu).T),axis=0)
   pick=np.r_[pick[:192],np.argsort(score+np.isin(np.arange(len(score)),pick[:192])*1.e20)[:576]]
  return h[pick],cat[side,grid3[pick]]
 result=[]
 best=min(parts,key=price)
 print(best,price(parts[0]),price(best),flush=True)
 for whiten,(left,right) in enumerate([best,best] if adaptive else [parts[0],best]):
  a,i=block(left);b,j=block(right)
  dist,idx=cKDTree(b).query(-a-Q[:,-1],k=4)
  take=dist.ravel().argsort()[:48]
  ids=np.column_stack((i[take//4],j[idx.ravel()[take]]))[:,np.argsort(left+right)]
  result.append(ids)
 zz=np.tile(z,(96,1)); ids=np.vstack(result)
 if adaptive:
  delta=np.column_stack(((G[ids]-g).reshape(96,18),np.ones(96)))
  dz=delta@T.T
  zz+=dz*np.minimum(.5,1/np.maximum(.01,np.abs(dz).max(axis=1)))[:,None]
 return zz,ids
d=np.load('L.npz')
anchors=list(p['x'][p['c'].argsort()[:6]])
for label in ['d29','L11','m308','s06']:
 z,i=load(label);anchors.append(np.r_[z,H[i].ravel()])
if adaptive:
 for label in ['E9','E4','E1','endproj320']:
  z,i=load(label);anchors.append(np.r_[z,H[i].ravel()])
z,I=map(np.vstack,zip(*(search(x) for x in anchors)))
z,c=optimize(z,I,[(5,.01,65),(4,.1,48),(2,.9,42)])
v=np.array([loss(x,G[i],3)for x,i in zip(z,I)])
np.savez('adaptive.npz' if adaptive else 'shared.npz',z=z,I=I,c=c,v=v)
print(np.nanmin(v.reshape(-1,2,48),2),flush=True)
for arm in range(2):
 jj=np.arange(len(z)).reshape(-1,2,48)[:,arm].ravel()
 j=jj[np.nanargmin(v[jj])]
 save((('warm','white') if adaptive else ('fixed','priced'))[arm],z[j],I[j],3)
 print(arm,j,v[j],flush=True)
