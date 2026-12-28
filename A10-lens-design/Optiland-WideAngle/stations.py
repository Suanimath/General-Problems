"""Relocate the physical stop, explicitly preserving nonzero mount clearances."""
from evolve import *
import band
def relocate(src,tag,N,slots):
 p=np.load('models/'+src+'.npz');base=p['z'][:N];I=p['I'][:N]
 print('hardware',cp.cuda.runtime.getDeviceProperties(0)['name'],base.dtype,'clearance',os.getenv('WIDE_GAP','default'))
 for slot in slots:
  band.MODE=search.MODE=slot
  z=base.copy()
  if slot<8 and slot!=int(p['slot']):z[:,31]=np.linspace(.1,9.9,len(z))
  c=search.rank(z,I,1,.001,3)
  ix=np.flatnonzero(c<5000)
  if not len(ix):print(slot,'none');continue
  z,i=z[ix],I[ix]
  z=tune(z,i,[(1,.01,47,3),(2,.1,49,3),(3,.95,48,4)])
  c=search.rank(z,i,4,.95,5)
  r=combined(cp.asarray(z),cp.asarray(G[i]),4,it=5)[:,0]
  j=c.argmin()
  print(slot,len(ix),'best',c[j],'predicted',c[j]**2*.000481595,'geo',float(cp.linalg.norm(r[j,:-61])*1.e3),'max_viol',float(cp.max(r[j,-53:-1])), 'mean bandwidth loss',np.mean(r[j,-61:-53].get()/.01611))
  search.stats(z,i,c,tag+'s'+str(slot))
if __name__=='__main__':relocate(sys.argv[1],sys.argv[2],int(sys.argv[3]),list(map(int,sys.argv[4:])))
