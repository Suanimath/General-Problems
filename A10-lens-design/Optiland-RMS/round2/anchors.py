from solve import *
import os
p=np.load('models/tr%d.npz'%MODE)
for idx in range(4):
 a=slice(idx*80,idx*80+80)
 for j in [0,1]:
  l=80*idx+p['c'][a].argsort()[j*13]
  z,i=p['z'][l],p['I'][l]
  v=loss(z,G[i],3)
  if v<10:
   print('slot',MODE,idx,j,v)
   save('models/a%d_%d%d'%(MODE,idx,j),z,i,3)
