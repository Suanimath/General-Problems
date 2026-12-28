"""Minimum build-clearance frontier with coupled index and geometry refinement."""
from polish import *
from precheck import precheck

def explore(src,dst,settings):
 task,x=prepare(src);task.extras=tuple(sorted(set(np.arange(.25,30.01,.25))-set(task.fields)))
 for gap,stop,margin,dlimit,emin,fmin in settings:
  task.gap=gap;task.margin=margin;task.dlimit=dlimit;task.stop_clearance=stop
  print('limits',gap,stop,margin,dlimit,emin,fmin)
  for n,m,steps in [(5,6,58),(7,8,34)]:
   x=run(task,x,n,m,steps,emin=emin,fnum=fmin,verbose=0)
  r,g,M=task.evaluate(x,8,9)
  name=dst+str(int(round(gap*1000)))
  save(name,x[:33],task.I,task.slot,x[33],x[34],predicted=float(np.mean((1.-M.v)**2)),margin=float(g.v.min()),gap=gap,stop_clearance=stop)
  d=report(name,256)
  q=precheck(get(name,False),np.arange(0,30.001,.125),96)
  print(name,'constraints',{k:float(v)for k,v in q.items()})
  if g.v.min()<-2.e-4 or not np.isfinite(r.v).all():break
if __name__=='__main__':
 explore(sys.argv[1],sys.argv[2],[(.05,.02,.005,.0199,23.53,3.803),(.1,.05,.01,.0198,23.54,3.806),(.2,.1,.015,.0195,23.55,3.81)])
