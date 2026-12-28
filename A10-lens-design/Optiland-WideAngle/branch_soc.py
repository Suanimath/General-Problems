"""Fixed-specification optical SQP with a second-order feasibility correction."""
from branch_refine import *
import branch_refine
def corrected(job,x,n,m,steps,emin,fnum,verbose):
 assert job.hold_nominal and 23.52<=x[33]<=24.48 and 3.80<=x[34]<=4.20
 cols=np.delete(np.arange(33),[np.argmax(abs(x[:16]))]+([31] if job.slot>=8 else []))
 scale=np.r_[[1.]*16,[3.]*15,1.,.4][cols]
 def evaluate(u):return job.evaluate(u,n,m)
 r,g,M=evaluate(x)
 old=polish.loss(r);feasible=g.v.min()>-1.e-7;best=old if feasible else np.inf;bx=x.copy()
 lm=1.e-6;corrections=0;traces=1
 for it in range(steps):
  dr=r.j[:,cols];dg=g.j[:,cols]
  step,dual=polish.qp(r.v,dr,g.v,dg,lm,scale)
  norm=np.max(abs(step)/scale)
  if norm>1.1 and lm<.01:
   lm*=min(10.,norm*1.3);continue
  y=x.copy();y[cols]+=step
  try:q,h,T=evaluate(y);traces+=1
  except (ValueError,ArithmeticError):lm*=8.;continue
  new=polish.loss(q)
  rho=np.minimum(.25,2.e-5+.65*dual)
  prior=old+np.maximum(0.,-g.v)@rho
  raw=new+np.maximum(0.,-h.v)@rho
  expected=prior-np.linalg.norm(r.v+dr@step)**2/8.-np.maximum(0.,-g.v-dg@step)@rho
  if h.v.min()<-8.e-8 and np.isfinite(new) and new<prior+max(1.e-8,.2*abs(expected)):
   # The second solve has no image residual. Seek only the lowest
   # wavefront-cost correction that clears the nonlinear contacts.
   qstep,_=polish.qp(np.zeros_like(q.v),q.j[:,cols],h.v-1.e-9,h.j[:,cols],max(lm,5.e-8),scale)
   if np.max(abs(qstep)/scale)<max(1.e-5,.6*norm):
    s=y.copy();s[cols]+=qstep
    try:
     p,b,A=evaluate(s);traces+=1
     val=polish.loss(p);merit=val+np.maximum(0.,-b.v)@rho
     if merit<raw or (b.v.min()>-1.e-7 and val<best and val<prior):
      q,h,T=p,b,A;y=s;raw=merit;new=val;corrections+=1
    except (ArithmeticError,ValueError):pass
  if raw<prior or (new<old and h.v.min()>-1.e-7):
   x,r,g,M=y,q,h,T
   if h.v.min()>-1.e-7 and new<best:feasible=True;best=new;bx=y.copy()
   lm*=.4 if prior-raw>.6*expected else (1. if prior-raw>.12*expected else 2.)
   old=new
  else:lm*=4.
  lm=np.clip(lm,2.e-12,.1)
  if norm<6.e-7 and g.v.min()>-1.e-7:break
 # A feasible incumbent may be substantially worse than the latest
 # point during a change of quadrature. Keep the latter for recovery.
 if feasible and (best<=old+1.e-11 or (n>=8 and g.v.min()<-2.e-7)):
  x=bx;r,g,_=evaluate(x)
 print('stage',n,m,'steps',it+1,'evaluations',traces,'second corrections',corrections,'score',polish.loss(r),'slack',g.v.min(),flush=True)
 return x
def main(spec):
 src,dst,slot,boot=spec.split(',')
 try:trial(src,'branch_'+dst,int(slot),int(boot),False)
 except (ArithmeticError,ValueError) as exc:print('failed',dst,exc,flush=True)
if __name__=='__main__':
 polish.run=corrected
 for spec in sys.argv[1:]:main(spec)
