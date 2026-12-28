"""Test finite shell transitions then release all geometry for nonparaxial optimization."""
from quartet import *
from shellseed import jump,matrix
def shellseed(src='shells',kind=0):
 data=np.load('models/'+src+'.npz')
 p=data['pairs'];z,i=load('models/'+str(data['source']))
 pair=np.tile(i,(len(p),1));pair[:,3:5]=p[:,:2].astype(int)
 # Pass both signs through identical optimization stages, record each branch.
 g={0:[.00095,.15],1:[0.],2:[.025,.225],3:[.013,.13]}[kind]
 sets=[]
 for t in g:
  Z,v=jump(z,i,pair,t)
  print('input gap',t,len(Z),sum(v))
  sets.append((Z[v],pair[v]))
 return tuple(map(np.concatenate,zip(*sets)))
def run(tag,kind=0):
 Z,J=shellseed(kind=kind)
 if kind==1:bondsearch(Z,J,tag,.05,.002,4.0796)
 else:
  if kind==3:set_gap(.005,.002,False,4.0796)
  sweep(Z,J,tag,1280)
  q=np.load('models/'+tag+'_ranks.npz')
  for sign in (-1,1):
   mask=np.sign(G[J[:,4],1]-G[J[:,3],1])==sign
   print('sign n5-n4',sign,'raw trials',sum(mask),'coarse quantile (um)',np.quantile(q['c'][mask],[0,.1,.5]),'top counts',np.count_nonzero(mask[q['short']]))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
