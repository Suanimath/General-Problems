"""Optical neighborhood enumeration, retaining full two-element interactions."""
from tight import *
from spectra import profile
from itertools import combinations,product
def neighbors(z,i,K,seed):
 rng=np.random.default_rng(seed)
 Q,T,x=profile(z,i,lam=5.e-6,mu=.08)
 idu=ok[np.unique(G[ok].round(7),axis=0,return_index=True)[1]]
 cats=[]
 for j,id0 in enumerate(i):
  dh=h[idu]-h[id0]
  v=Q[:,-1]+dh@Q[:,j*3:j*3+3].T
  du=dh@T[:,j*3:j*3+3].T+T[:,-1]
  P=np.delete(Q[:,:18],slice(3*j,3*j+3),1)
  P=np.eye(19)-P@np.linalg.solve(P.T@P+np.eye(15)*4e-9,P.T)
  metric=np.linalg.norm(dh,axis=1)
  costs=[np.sum(v*v,1),np.linalg.norm((G[idu]-G[id0])@U.T,axis=1),metric,np.sum(v*(v@P),1)+metric**2*4e-9]
  seen={tuple(G[id0].round(7))};ids=[id0]
  for l in range(K-1):
   start=0 if l<14 or seed==0 else rng.integers(0,l*2)
   for a in np.argsort(costs[l%4])[start:]:
    key=tuple(G[idu[a]].round(7))
    if key not in seen:seen.add(key);ids.append(idu[a]);break
  cats.append(ids)
 return np.array(cats),Q,T
def cases(z,i,K,level,seed):
 cats,Q,T=neighbors(z,i,K,seed)
 if level<=3:
  data=[i[None]]
  for s in range(1,level+1):
   idx=np.indices([K-1]*s).reshape(s,-1).T+1
   for part in combinations(range(6),s):
    j=np.tile(i,(len(idx),1));j[:,part]=cats[list(part),idx];data.append(j)
  J=np.vstack(data)
 else:
  J=cats[np.arange(6),np.indices((K,)*6).reshape(6,-1).T]
 # Warm-start all glass substitutions with paraxial power preserved.
 delta=np.column_stack(((h[J]-h[i]).reshape(-1,18),np.ones(len(J))))
 dz=delta@T.T
 raw=pack(z[None],i[None])[0]
 dt=np.minimum(.87,1.1/np.maximum(.01,np.max(np.abs(dz),axis=1)))
 X=raw[:25]+dt[:,None]*dz
 Z=transport(X,np.full_like(G[J],1.65),G[J])
 return Z,J
def solve_designs(Z,J,tag,subset=1000):
 print('proposals',len(Z))
 results=[]
 for a in range(0,len(Z),576):
  b=a+576;I=J[a:b];z=Z[a:b]
  U=tune(z,I,[(4,.009,22,2),(4,.055,27,2)])
  y=optical(cp.asarray(U),cp.asarray(G[I]),6,False,1.,1.,3)[:,0]
  score=cp.sqrt(merit(y,.085)).get()*1e3
  results.append((U,I,score))
  if a%2304==0:print('round',a,np.round(np.nanquantile(score,[0,.1,.5]),6))
 z,i,c=map(np.concatenate,zip(*results))
 ix=c.argsort()[:subset]
 print('selected',len(ix),'score',np.nanmin(c))
 bank=[]
 for a in range(0,len(ix),512):
  j=ix[a:a+512];bank.append(tune(z[j],i[j],[(6,.12,50,2),(7,.97,50,3)]))
 Z=np.vstack(bank);I=i[ix]
 y=optical(cp.asarray(Z),cp.asarray(G[I]),7,False,1.,1.,4)[:,0]
 c=cp.sqrt(merit(y,1.)).get()*1.e3
 keep=np.argsort(c)[:128]
 stats(Z[keep],I[keep],tag)
if __name__=='__main__':
 z,i=load('models/'+sys.argv[1])
 Z,J=cases(z,i,*map(int,sys.argv[3:]))
 solve_designs(Z,J,sys.argv[2])
