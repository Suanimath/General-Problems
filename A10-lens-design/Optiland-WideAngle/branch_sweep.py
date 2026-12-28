"""Continue the real entrance-pupil radius under all standard image constraints."""
from branch_aperture import *
from shadow import labels
class Widen(Task):
 def pull(self,x):
  cur=launch(self.so,x,self)
  if cur.v.min()<1.:raise ArithmeticError('folded pupil')
  log=np.log(cur.v/self.base)
  return D(self.weights@log,(self.weights/cur.v)@cur.j)
 def evaluate(self,x,n,m):
  r,g,M=super().evaluate(x,n,m)
  if self.target:return r,cat([g,self.pull(x)-self.target]),M
  return r,g,M
def sweep(key,out,seq):
 assert key.startswith('branch_') and out.startswith('branch_')
 data=np.load('models/'+key+'_expansion.npz')
 i=data['I'];slot=int(data['slot']);x=data['x']
 task=Widen(i,slot,gap=.05,margin=.003)
 task.full_stop=False;task.hold_nominal=True;task.stop_clearance=.02;task.dlimit=.019935
 task.extras=tuple(sorted(set(np.arange(.125,30.01,.125))-set(task.fields)))
 task.so=build();task.base=data['W'];task.weights=data['weights']
 profile=json.loads(Path('runs/'+key+'_expansion.json').read_text())
 rows=[];start=None
 for l,p in enumerate(seq):
  task.target=float(p)/1000.
  if l:
   for n,m,it in ([(4,5,31),(6,7,27),(8,9,23)]if p>=2. else [(7,8,16),(8,9,26)]):
    x=polish.run(task,x,n,m,it,23.52,3.8,0)
  r,g,M=task.evaluate(x,8,9);arg=prescription(x[:33],i,slot,x[33],x[34])
  d=mtf(arg,256);q=precheck(arg,np.arange(0.,30.001,.125),120)
  if start is None:start=(polish.loss(r),d['score'][0])
  name=out+'_'+str(l)
  save(name,x[:33],i,slot,x[33],x[34],predicted=polish.loss(r),margin=float(g.v.min()))
  active=[(labels(task)+['log_pupil'])[j]for j in np.flatnonzero(g.v<5.e-7)]
  row=dict(key=name,step=l,target=task.target,measured=float(task.pull(x).v),continuous=polish.loss(r),score_256=d['score'][0],
       quadratic_cost=profile['weighted']['predicted_cost_0p1pct']*p*p,
       actual_cost=polish.loss(r)-start[0],actual_cost_256=d['score'][0]-start[1],
       active=active,slack=g.v.min(),checks={k:float(v)for k,v in q.items()})
  rows.append(row)
  print('step',l,p,'actual',row['measured'],'score',row['score_256'],'cost',row['actual_cost'],'quadratic',row['quadratic_cost'],'slack',row['slack'],'active',active,flush=True)
  Path('runs/'+out+'_continuation.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':sweep(sys.argv[1],sys.argv[2],list(map(float,sys.argv[3:])))
