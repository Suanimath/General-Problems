"""Project the hardest catalog choices first to avoid material relaxation bias."""
from tree3 import *
def hardness(X,F,I):
 parts=[]
 for b in range(0,len(X),320):
  sub=slice(b,b+320)
  x,f,i=X[sub],F[sub],I[sub]
  _,u,_,p,c=expand(x,f,i,~f,1)
  side=np.argmax(u!=f[p],axis=1)
  v=np.full(f.shape,np.inf)
  np.minimum.at(v,(p,side),c)
  v[f]=-np.inf;parts.append(v)
 return np.vstack(parts)
def select(F,I,C,K):
 quota=max(1,min(9,K//22))
 base=trim(F,I,C,len(C))
 count={};subset=[]
 for j in base:
  key=tuple(I[j,:2])
  if count.get(key,0)<quota:subset.append(j);count[key]=count.get(key,0)+1
  if len(subset)>=K*0.56:break
 subset=np.array(list(dict.fromkeys([*subset,*base]))[:K])
 return subset[np.argsort(C[subset])]
def run(tag,root='hullroot',width=126,top=12,budget=1152,mode='hard'):
 q=np.load('models/'+root+'.npz')
 X,F,I,C=q['x'],q['fixed'],q['I'],q['c']
 idx=np.argsort(C)[:max(width*2,196)]
 X,F,I,C=X[idx],F[idx],I[idx],C[idx]
 depth=np.sum(~F[0])
 for d in range(depth):
  est=hardness(X,F,I)
  score=np.sqrt(C**2+1.e6*np.maximum(0.,np.max(est,axis=1)))
  rank=select(F,I,score,width)
  print('project',d,'best continuous',C.min(),'best conditional',score.min(),'front pairs',len(np.unique(I[rank,:2],axis=0)))
  X,F,I,C,est=X[rank],F[rank],I[rank],C[rank],est[rank]
  focus=est.argmax(axis=1)
  if mode!='hard':focus[:]=int(mode[d])-1
  active=np.zeros_like(F);active[np.arange(len(focus)),focus]=True
  assert not np.any(F & active)
  print('next slots',np.bincount(focus,minlength=6))
  Y,U,H,p,extra=expand(X,F,I,active,top*(2 if d==depth-1 else 1))
  cost=np.sqrt(np.maximum(C[p]**2+1.e6*extra,0.))
  sel=select(U,H,cost,budget)
  Y,U,H=Y[sel],U[sel],H[sel]
  print('expanded',len(cost),'unique shortlist',len(sel),'cost',np.round(np.quantile(cost[sel],[0,.1,.5]),7))
  if d==depth-1:
   assert U.all()
   Z=transport(Y[:,:25],np.full_like(G[H],1.65),G[H])
   sweep(Z,H,tag,800)
   return
  X,C=runblocks(Y,U,[(4,.022,34,2,.002),(6,.16,50,3,.009)])
  I=H;F=U
  np.savez('models/'+tag+'_d'+str(d)+'.npz',x=X,fixed=F,I=I,c=C)
if __name__=='__main__':run(*sys.argv[1:3],*map(int,sys.argv[3:6]),mode=sys.argv[6] if len(sys.argv)>6 else 'hard')

