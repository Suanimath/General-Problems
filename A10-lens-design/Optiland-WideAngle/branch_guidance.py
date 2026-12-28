"""Compare an entrance-pupil priority with a stratified held-out sample."""
from evolve import *
import screen,resource
screen.absorb.update(json.loads(Path('runs/bulk_power.json').read_text())['known'])
def compare(source,tag):
 assert tag.startswith('branch_') and MODE==4
 p=np.load('models/'+source+'.npz');x=p['z'];I=p['I'];n=len(x)//2
 assert n*2==len(x)
 rz,ri=load('branch_cone2')
 results=[];stats={}
 print('device',cp.cuda.runtime.getDeviceProperties(0)['name'],'dtype',x.dtype,flush=True)
 # Equal iterate limits for every ray-traceable row, no intermediate promotion.
 for j,label in enumerate(('wide','control')):
  z=np.vstack((x[n*j:n*(j+1)],rz))
  i=np.vstack((I[n*j:n*(j+1)],ri))
  good=search.rank(z,i,0,.004,3)<1.e3
  orig=np.flatnonzero(good);z=z[good];i=i[good]
  z=tune(z,i,[(0,.004,42,3),(1,.017,58,3),(1,.08,40,3),(2,.13,65,4),(3,.91,62,4)],True)
  c=search.rank(z,i,4,1.,5);scores=np.full(len(c),np.inf)
  a=np.flatnonzero(np.isfinite(c)&(c<3.40))
  for b in range(0,len(a),8):
   k=a[b:b+8];scores[k]=screen.measure(z[k],i[k],MODE,efl,fnum,128)[0]
  sel=np.flatnonzero((orig<n)&np.isfinite(scores))
  order=sel[np.argsort(scores[sel])]
  for l,k in enumerate(order[:4]):save(tag+'_'+label+str(l),z[k],i[k],MODE,efl,fnum,proxy=c[k],screen=scores[k])
  ref=float(scores[orig==n][0]);u=scores[sel]
  info=dict(start=n,traceable=len(orig)-1,rankable=len(sel),reference=ref,
     hit_within_half_percent=int(np.sum(u<1.005*ref)),hit_within_one_percent=int(np.sum(u<1.01*ref)),
     loss_quantiles=np.quantile(u,[0.,.1,.25,.5,.75,.9,1.]).tolist())
  print(label,info,flush=True)
  stats[label]=info;results.append((z,i,c,scores,orig,np.full(len(orig),j)))
 z,i,c,s,o,b=map(np.concatenate,zip(*results))
 np.savez('models/'+tag+'.npz',z=z,I=i,proxy=c,screen=s,origin=o,group=b,slot=MODE,efl=efl,fno=fnum)
 stats['peak_rss_MiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.
 Path('runs/'+tag+'_comparison.json').write_text(json.dumps(stats,indent=2)+'\n')
if __name__=='__main__':compare(*sys.argv[1:])
