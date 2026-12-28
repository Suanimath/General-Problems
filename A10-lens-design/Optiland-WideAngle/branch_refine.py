"""Short geometry continuation followed by direct overlap-area optimization."""
from optimize import *
import optimize,optical,polish
from precheck import precheck
bulk=json.loads(Path('runs/bulk_power.json').read_text())['known']
optimize.absorption=optical.absorption=lambda key:np.asarray(bulk[key])

def geo(a,slot,idx,atten,pr,fields,n,m):
 weights=grid(1)[1:-3,2]
 pos=pr[:,:,5:,:2];centroid=(pos*weights[:,None]).sum(2).sum(1)/3.
 r=(pos-centroid[:,None,None,:])*np.sqrt(weights[:,None]/12.)/.01611
 mt=pr[:,:,2,3]-pr[:,:,1,3];ms=pr[:,:,4,2]-pr[:,:,3,2]
 signs=np.array([0.,1.]);width=mt[:,:,None]*(1.-signs)+ms[:,:,None]*signs
 bw=(20.*4./np.pi*wl[:,None]/width).sum(1)/3.
 return cat([r,bw]),1.-bw

def trial(seed,tag,slot=None,boot=80,fast=False):
 assert tag.startswith('branch_')
 z,i=load(seed)
 cfg=json.loads(Path('models/'+seed+'.json').read_text())
 if slot is None:slot=cfg['slot']
 task=Task(i,slot,gap=.05,margin=.003)
 task.full_stop=not bool(int(os.getenv('BRANCH_CONE','0')));task.stop_clearance=float(os.getenv('BRANCH_CLEAR','.02'));task.dlimit=.019935
 task.extras=tuple(sorted(set(np.arange(.125,30.01,.125))-set(task.fields)))
 task.hold_nominal=True
 x=np.r_[z,23.52015,3.80005]
 if boot:
  optimize.otf=geo
  try:x=polish.run(task,x,4,4,boot,23.52,3.8,0)
  finally:optimize.otf=otf
 for n,m,it in ([(4,5,46),(6,7,35)]if fast else [(4,5,65),(6,7,56),(8,9,40)]):
  x=polish.run(task,x,n,m,it,23.52,3.8,0)
 r,g,M=task.evaluate(x,8,9)
 args=prescription(x[:33],i,slot,x[33],x[34])
 d=mtf(args,256);q=precheck(args,np.arange(0.,30.001,.125),120)
 print(tag,polish.loss(r),g.v.min(),d['score'],np.min(d['absorption_only_transmission']),d['min_travel'],q['max_d'])
 save(tag,x[:33],i,slot,x[33],x[34],predicted=polish.loss(r),margin=float(g.v.min()))
 d['checks']={k:float(v)for k,v in q.items()}
 Path('runs/'+tag+'_256.json').write_text(json.dumps(d,indent=2)+'\n')
 return d['score'][0]
if __name__=='__main__':
 for spec in sys.argv[1:]:
  src,out,slot,boot,fast=spec.split(',')
  try:trial(src,'branch_'+out,int(slot) if slot else None,int(boot),bool(int(fast)))
  except (ArithmeticError,ValueError) as e:print('failed',out,e)
