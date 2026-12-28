"""Joint catalog recovery for a redistributed object-side lens count.

A geometry's reduced powers and drifts stay fixed under a glass move.
Use constrained convex relaxation to locate a new chromatic balance,
then project the whole tuple back to catalog and re-fit real rays.
"""
from glassflow import *
import glassflow as gf, screen, resource
bulk=json.loads(Path('runs/bulk_power.json').read_text())['known']
screen.absorb.update(bulk)
ordinary=np.array([j for j in regular if names[j] in bulk and max(bulk[names[j]])<.015])
gf.regular=ordinary

def solve(inputs,tag,seed,N=84):
 assert tag.startswith('branch_')
 rng=np.random.default_rng(seed)
 rows=[]
 for src in inputs.split(','):
  p=np.load('models/'+src+'.npz')
  assert int(p['slot'])==MODE
  valid=np.flatnonzero(np.isfinite(p['screen']))
  idx=valid[:N//len(inputs.split(','))]
  rows.append((p['z'][idx],p['I'][idx]))
 z,i=map(np.concatenate,zip(*rows))
 print('device',cp.cuda.runtime.getDeviceProperties(0)['name'],'slot',MODE,'seeds',len(z),'ordinary',len(ordinary),flush=True)
 x=relax(z,i,[(1,.008,65,.001,0.),(1,.025,65,.002,0.),(2,.07,63,.003,.00003)])
 # The gray box may move the pupil strongly. Discrete re-projections
 # use each catalog's own exact three-line refractive-index tuple.
 h=x[:,33:].reshape(-1,8,3);tree=cKDTree(coords[ordinary])
 _,neighbors=tree.query(h,k=12)
 raw=[i]
 for t in range(5):
  choice=np.zeros_like(i) if t==0 else np.floor(12*rng.random(i.shape)**(5.-.7*t)).astype(int)
  pick=ordinary[np.take_along_axis(neighbors,choice[:,:,None],axis=2)[:,:,0]]
  use=np.isin(i,rare) | (rng.random(i.shape)<max(0.,.12*(t-1)))
  raw.append(np.where(use,i,pick))
 I=np.concatenate(raw)
 Z=np.vstack([z,unpack(np.tile(x,(len(raw)-1,1)),I[len(z):])])
 np.savez('models/'+tag+'_relaxed.npz',x=x,I=i)
 rows=[]
 for pos in range(0,len(Z),252):
  a=Z[pos:pos+252];b=I[pos:pos+252]
  ok=search.rank(a,b,0,.004,3)<1.e3
  if ok.any():
   a=tune(a[ok],b[ok],[(1,.012,50,3),(1,.072,44,3)])
   rows.append((a,b[ok],search.rank(a,b[ok],2,.08,4),pos+np.flatnonzero(ok)))
 Z,I,c,orig=map(np.concatenate,zip(*rows))
 keep=np.unique(I[np.argsort(c)],axis=0,return_index=True)[1]
 use=np.argsort(c)[np.sort(keep)[:173]]
 z=Z[use];i=I[use];orig=orig[use]
 z=tune(z,i,[(2,.13,65,4),(3,.92,57,4)],True)
 g=search.rank(z,i,4,1.,5);scores=np.full(len(z),np.inf)
 valid=np.flatnonzero(np.isfinite(g)&(g<3.5))
 for j in range(0,len(valid),8):
  ix=valid[j:j+8];scores[ix]=screen.measure(z[ix],i[ix],MODE,efl,fnum,128)[0]
 order=np.argsort(scores)
 np.savez('models/'+tag+'.npz',z=z[order],I=i[order],origin=orig[order],screen=scores[order],proxy=g[order],slot=MODE,efl=efl,fno=fnum)
 for j,q in enumerate(order[:8]):
  if np.isfinite(scores[q]):
   print(j,scores[q],g[q],orig[q],[names[l]for l in i[q]])
   save(tag+'_'+str(j),z[q],i[q],MODE,efl,fnum,screen=scores[q],proxy=g[q])
 print('valid',len(valid),'rss MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.)
if __name__=='__main__':solve(sys.argv[1],sys.argv[2],*map(int,sys.argv[3:]))
