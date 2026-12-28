"""Continuation of difficult placements. Freeze any design that can reach full
aperture, then refit the collection at the required fields in a single batch."""
from stopmove import *
import stopmove as st
def setfactor(u):
 st.factor=u;adj.fnum=4.07985/(.12+.88*u)
def good(z,i,k=4):
 return evaluate_stop(z,i,k)<1.e4
def run2(tag,slots):
 adj.invoke=scaled
 anchors='bassarab pmk psk lah52 bsm7 altbasin_1 altpairs_0 rear_1 rear_2 rear_3'.split()
 Z,I=shortlist(anchors+['scan.npz'],612);Z,I=Z[:40],I[:40]
 for plane in (False,True):
  variants=[s for s in slots if not plane or s in (6,17)]
  if not variants:continue
  setup(plane)
  for slot in variants:
   adj.MODE=solve.MODE=slot;solve.grid.cache_clear()
   X=Z.copy()
   if slot<6:X[:,23]=np.linspace(.1,9.9,len(X))
   z=X.copy();stage=np.zeros(len(z))
   # Descend until each design finds a viable initial field.
   for a in np.r_[1.,.96,.90,.82,.74,.66,.58,.50,.42,.34,.26,.18,.11,.06]:
    setfactor(a);ok=good(z,I,7)&(stage==0.)
    stage[ok]=a
   print('seed',plane,slot,np.unique(stage,return_counts=True))
   # Do not let an otherwise useful geometry become locked at a tiny field.
   for j in range(28):
    use=np.where((stage>0.)&(stage<.999999))[0]
    if not len(use):break
    # Bring entrants to a common difficulty without discarding more advanced starts.
    a=min(stage[use]);sel=use[stage[use]<=a+.01]
    setfactor(a)
    v=tune(z[sel],I[sel],[(4,.025,15,3),(6,.20,13,4)])
    u=stage[sel].copy();q=stage[sel].copy()
    for step in (1.,min(1.,a+.14),min(1.,a+.07),min(1.,a+.035),min(1.,a+.015),a):
     if step<=a:continue
     setfactor(step)
     ok=(step>u)&good(v,I[sel],7)
     z[sel[ok]]=v[ok];u[ok]=step
    stage[sel]=np.where(u>q,u,0.)
   setfactor(1.)
   ix=np.flatnonzero(stage>.999999)
   print('full starts',int(plane),slot,len(ix))
   if not len(ix):continue
   z=tune(z[ix],I[ix],[(4,.015,66,3),(6,.165,56,4),(7,1.,48,4),(13,2.,41,5)])
   score=evaluate_stop(z,I[ix],13)
   print('fit',int(plane),slot,len(z),float(score.min()),'within 1um',int((score<1.).sum()))
   np.savez('models/'+tag+'_%02d_%d.npz'%(slot,plane),z=z,I=I[ix],c=score)
if __name__=='__main__':run2(sys.argv[1],list(map(int,sys.argv[2:])))

