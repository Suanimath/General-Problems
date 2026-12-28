"""Secondary control at exactly 24 mm, f/4 and useful minimum air gaps."""
from polish import *
from precheck import precheck

def nominal(src,dst):
 task,x=prepare(src,gap=.05,margin=.005)
 task.hold_nominal=True;task.dlimit=.0198;task.stop_clearance=.02
 task.extras=tuple(sorted(set(np.arange(.25,30.01,.25))-set(task.fields)))
 e=x[33];f=x[34]
 for t in [.25,.5,.75,1.]:
  x[33]=(1.-t)*e+24.*t;x[34]=(1.-t)*f+4.*t
  x=run(task,x,4,5,38,verbose=0)
 x=run(task,x,6,7,53,verbose=0);x=run(task,x,8,9,32,verbose=0)
 r,g,M=task.evaluate(x,8,9)
 print('final',g.v.min(),x[-2:]);assert g.v.min()>-1.e-5
 save(dst,x[:33],task.I,task.slot,x[33],x[34],predicted=float(np.mean((1.-M.v)**2)),margin=float(g.v.min()),gap=task.gap,stop_clearance=task.stop_clearance)
 report(dst,256)
 q=precheck(get(dst,False),np.arange(0,30.001,.125),96)
 print('constraints',{k:float(v)for k,v in q.items()})
if __name__=='__main__':nominal(sys.argv[1],sys.argv[2])
