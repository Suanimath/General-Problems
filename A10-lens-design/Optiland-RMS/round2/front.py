"""Dense front group. Nonlinear joint refinement after conditioning on the rear block."""
from activepairs import *
def front(tag,label,K,L):
 z,i=load('models/'+label)
 idx=ok[np.unique(G[ok].round(7),axis=0,return_index=True)[1]]
 Q,T,x=tangent(z,i,2.5e-6,.06,.005,6e-6)
 V=[(h[idx]-h[j])@Q[:,3*l:3*l+3].T for l,j in enumerate(i[:2])]
 a=cp.asarray(V[0]+Q[:,-1]);b=cp.asarray(V[1]);pace(cp)
 score=(cp.sum(a*a,1)[:,None]+cp.sum(b*b,1)[None,:]+2*a@b.T).get()
 sel=[]
 for l,n in enumerate((K,L)):
  old=i[l];pots=[old]
  for f in ['full','apr','lat11','tq11']:
   bank=np.load('models/'+f+'.npz');pots.extend(bank['I'][bank['c'].argsort()[:15],l])
  near=np.linalg.norm(h[idx]-h[old],axis=1)
  v=np.linalg.norm((G[idx]-G[old])@U.T,axis=1)
  alone=np.sum((V[l]+Q[:,-1])**2,axis=1)
  orders=[idx[np.argsort(a)]for a in [np.min(score,axis=1-l),alone,near,v,near+abs(h[idx,0]-h[old,0])*1.1]]
  seen=set();res=[]
  for k in list(dict.fromkeys(pots))+list(np.array(orders).T.ravel()):
   key=tuple(G[k].round(7))
   if key in seen:continue
   seen.add(key);res.append(k)
   if len(res)>=n:break
  sel.append(np.array(res))
 m=K*L;J=np.tile(i,(m,1));J[:,0]=np.repeat(sel[0],L);J[:,1]=np.tile(sel[1],K)
 Z=transport(np.tile(z,(m,1)),G[i],G[J])
 print('catalog Cartesian',K,L)
 solve_designs(Z,J,tag,subset=1536)
if __name__=='__main__':front(*sys.argv[1:3],*map(int,sys.argv[3:5]))
