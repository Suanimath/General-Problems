"""Structured multi-glass trials (fixed first two lenses, four jointly variable)."""
from sweep3 import *
from spacing import set_gap
from joined import solve as bondsearch
def coherent(z,i,J):
 Z=transport(np.tile(z,(len(J),1)),G[i],G[J])
 n,m=G[i[3:5],1];u,v=G[J[:,3],1],G[J[:,4],1]
 phi=(1-n)*z[7]+(m-1)*z[8];dc=z[8]-z[7]
 c=np.divide(phi-(v-1)*dc,v-u,out=np.full_like(v,z[7]),where=abs(v-u)>.04);c=np.clip(c,z[7]*1.12,z[7]*.8)
 Z[:,7]=c;Z[:,8]=c+dc;return Z
def choices(label,lens,K):
 z,i=load('models/'+label);q=np.load('models/'+lens+'_ranks.npz');cats=[]
 for l,k in enumerate(K,2):
  use=[i[l]]
  for j in q['I'][q['c'].argsort(),l]:
   if j not in use:use.append(j)
   if len(use)>=k:break
  cats.append(np.array(use))
  print('ranked',l+1,[names[a]for a in use])
 return cats
def search(src,tag,K,join):
 z,i=load('models/'+src);cats=choices('bassarab','scan',K)
 J=np.tile(i,(np.prod(K),1));J[:,2:]=np.stack(np.meshgrid(*cats,indexing='ij'),axis=-1).reshape(-1,4)
 Z=coherent(z,i,J)
 if join:bondsearch(Z,J,tag,.05,.002,4.0796)
 else:sweep(Z,J,tag,1440)
if __name__=='__main__':search(sys.argv[1],sys.argv[2],list(map(int,sys.argv[4:])),int(sys.argv[3]))

