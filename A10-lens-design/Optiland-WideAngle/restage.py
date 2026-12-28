"""Re-optimize high-ranked glass sets with revised gap/stop clearances."""
from evolve import *
def restage(dst,parents):
 Z=[];I=[];used=set()
 packs=[np.load('models/'+label+'.npz') for label in parents]
 for rank in range(256):
  for p in packs:
   if rank>=len(p['z']):continue
   j=p['I'][rank]
   if tuple(j) in used:continue
   Z.append(p['z'][rank]);I.append(j);used.add(tuple(j))
 print('unique sets',len(Z))
 search.stage(np.stack(Z),np.stack(I),dst,[(1,.012,40,3),(1,.095,65,3)],360)
if __name__=='__main__':restage(sys.argv[1],sys.argv[2:])
