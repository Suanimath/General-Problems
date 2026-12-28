"""Trace a sequence of larger clear apertures at the same prescribed focal length."""
from spacing import *
def follow(files,tag,seq,cement,guard,gap):
 Z,I=shortlist(files,620)
 print('anchors',len(Z),cement,'EFL',49.5+guard)
 if cement:Z[:,8]=Z[:,7];Z[:,19]=0.
 for fno in seq:
  set_gap(gap,guard,cement,fno)
  Z=tune(Z,I,[(4,.014,32,2),(6,.15,42,3),(7,.95,44,3)])
  if cement:Z[:,8]=Z[:,7];Z[:,19]=0.
  g=cp.asarray(G[I])
  y=optical(cp.asarray(Z),g,13,False,1.,1.,4)[:,0]
  score=cp.sqrt(merit(y,.95)).get()*1.e3
  name=tag+str(round(fno*10000))
  np.savez('models/'+name+'.npz',z=Z,I=I,c=score)
  print('fno',fno,'base',round(score[0],7),'best',round(np.nanmin(score),7),'under 0.175',sum(score<.175))
  for n,j in enumerate(np.argsort(score)[:2]):
   cfg=dict(gap=gap,reserve=guard,cement=cement,fno=fno,slot=MODE,efl=49.5+guard,ids=[names[a]for a in I[j]],z=Z[j].tolist(),proxy_um=score[j],grid=13)
   print(name,n,j,score[j],cfg['ids'])
   json.dump(cfg,open('models/%s_%s.json'%(name,n),'w'))
def sweep():
 follow(['bassarab','pmk','psk','rear.npz','altbasin.npz','altpairs.npz','cold.npz','bridge.npz','rearbond.npz','lcfull.npz','front.npz'],'opening',[4.0796,4.06,4.04,4.02,4.,3.98,3.96,3.94,3.9202],False,.00045,.0002)
 follow(['rearbond_0','bsm7','rearbond.npz','jc.npz','jp.npz','joined.npz','rear.npz','altpairs.npz','altbasin.npz'],'bondf',[4.0796,4.06,4.04,4.02,4.],True,.002,.05)
if __name__=='__main__':sweep()
