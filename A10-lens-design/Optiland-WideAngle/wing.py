"""Fit competition frequencies while constraining the measured dip near 27 degrees.

The extra MTF values enter as inequalities. The objective still contains
only the eight standard field/direction terms.
"""
from polish import *
from precheck import precheck

class GuardedTask(Task):
 def evaluate(self,x,n,m):
  r,g,M=super().evaluate(x,n,m)
  nf=len(self.fields);stride=(len(r.v)-2*nf)//nf
  assert len(r.v)==nf*(2+stride)
  primary=cat([r[:8],r[2*nf:2*nf+4*stride]])
  extra=M[4:,0]-self.floor
  return primary,cat([g,extra]),M[:4]

def refine(src,dst,targets):
 p=json.load(open('models/'+src+'.json'));z,i=load(src)
 x=np.r_[z,p['efl'],p['fno']]
 task=GuardedTask(i,p['slot'],fields=(0.,10.,20.,30.,26.,26.75,27.25,27.75,28.5),gap=.05,margin=.003)
 task.full_stop=True;task.dlimit=.019935;task.stop_clearance=.02
 task.extras=tuple(sorted(set(np.arange(.125,30.01,.125))-set(task.fields)))
 for target in targets:
  task.floor=target
  for n,m,steps in [(5,6,45),(7,8,50)]:
   x=run(task,x,n,m,steps,emin=23.522,fnum=3.8005,verbose=0)
  r,g,M=task.evaluate(x,8,9)
  name=dst+str(int(round(1000*target)))
  save(name,x[:33],i,task.slot,x[33],x[34],predicted=loss(r),margin=float(g.v.min()),gap=.05,wing_constraint=target)
  d=report(name,256)
  print(name,'min slack',g.v.min(),'score',d['score'][0])
if __name__=='__main__':refine(sys.argv[1],sys.argv[2],map(float,sys.argv[3:]))
