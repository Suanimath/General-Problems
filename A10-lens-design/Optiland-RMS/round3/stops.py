"""Compare 12 vertex stops and 5 independent air stops with the same catalogues."""
from tight import *
import solve as sol,sq
def run():
 anchors='bassarab pmk psk lah52 bsm7 altbasin_1 altpairs_0 rear_1 rear_2 rear_3'.split()
 Z,I=shortlist(anchors+['scan.npz'],612)
 Z,I=Z[:48],I[:48]
 print('same start count',len(Z))
 for slot in [11,3,10,12,9,2,13,4,8,7,6,1,14,15,16,17,5]:
  adj.MODE=sol.MODE=sq.MODE=slot;sol.grid.cache_clear()
  t=Z.copy()
  if slot<6:t[:,23]=np.linspace(.1,9.9,len(t))
  q=tune(t,I,[(4,.016,68,2),(6,.12,44,3),(7,.96,47,3)])
  y=optical(cp.asarray(q),cp.asarray(G[I]),13,False,1.,1.,6)[:,0]
  score=cp.sqrt(merit(y,1.)).get()*1000
  best=np.nanargmin(score)
  print('stop',slot,'same',round(score[0],7),'best',round(score[best],7),'valid proxy',sum(score<3.))
  np.savez('models/stop%02d.npz'%slot,z=q,I=I,c=score)
  if score[best]<.19:
   save_sq('models/stop%02d'%slot,np.r_[q[best],49.501],I[best])
if __name__=='__main__':run()
