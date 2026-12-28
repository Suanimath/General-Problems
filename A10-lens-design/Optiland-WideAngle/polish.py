"""Damped least-squares SQP using the true complex OTF overlap integral."""
from optimize import *
from scipy.linalg import cho_factor,cho_solve

def qp(r,j,g,t,lam,scale):
 # Diagonally normalized dual nonnegative QP. At most a few caps and gaps
 # are active. Null geometric scale modes are removed by LM damping.
 a=j.T@j+np.diag(lam/scale**2)
 w=cho_solve(cho_factor(a),np.column_stack([-j.T@r,t.T]))
 m=t@w;b=-g-m[:,0]
 diag=np.sqrt(np.maximum(1.e-18,np.diag(m[:,1:])))
 S=m[:,1:]/diag[:,None]/diag[None,:]+np.eye(len(g))*1.e-11
 b=b/diag
 eta=np.zeros_like(b);active=np.zeros(len(g),bool)
 for it in range(250):
  dual=b-S@eta;dual[active]=-np.inf
  k=np.argmax(dual)
  if dual[k]<1.e-12:break
  active[k]=True
  for l in range(len(g)):
   p=np.nonzero(active)[0]
   try:u=np.linalg.solve(S[np.ix_(p,p)],b[p])
   except np.linalg.LinAlgError:u=np.linalg.lstsq(S[np.ix_(p,p)],b[p],rcond=1.e-10)[0]
   if np.min(u)>=-1.e-15:
    eta[p]=np.maximum(0.,u);break
   v=eta[p];alpha=np.divide(v,v-u,out=np.full(len(v),np.inf),where=u<0.)
   drop=np.argmin(alpha)
   eta[p]+=alpha[drop]*(u-v);eta[p[drop]]=0.;active[p[drop]]=False
   if not active.any():break
 step=w[:,0]+w[:,1:]@(eta/diag)
 return step,eta/diag
def loss(r):return r.v@r.v/len(activefields)
activefields=range(8)
def run(job,x,n,m,steps,emin=23.521,fnum=3.8005,verbose=1):
 scale=np.r_[[1.]*16,[3.]*15,1.,.4,.5,.04]
 # Hold one nonzero power as gauge. EFL and nominal f/# are independent.
 fixed=[np.argmax(abs(x[:16]))]+([]if job.slot<8 else [31])
 if getattr(job,'hold_nominal',False):fixed.extend([33,34])
 cols=np.delete(np.arange(35),fixed)
 def evaluate(x):
  r,g,M=job.evaluate(x,n,m)
  h=D(x,np.eye(35))
  g=cat([g,h[33]-emin,24.479-h[33],h[34]-fnum,4.199-h[34]])
  return r,g,M
 r,g,M=evaluate(x);t0=time.monotonic()
 lm=1.e-6;old=loss(r);best=old;xx=x.copy();feasible=g.v.min()>=-2e-7
 for l in range(steps):
  j=r.j[:,cols];a=g.j[:,cols]
  d,du=qp(r.v,j,g.v,a,lm,scale[cols])
  step=np.zeros(35);step[cols]=d;sz=np.max(abs(step)/scale)
  if sz>1.25 and lm<.01:
   lm*=min(10.,sz*1.1);continue
  test=x+step
  try:
   q,h,T=evaluate(test);new=loss(q)
   if not np.isfinite(new):raise ArithmeticError('nan')
  except ArithmeticError:
   lm*=8;continue
  # Filter with adaptive exact penalty, scaled to the current KKT multipliers.
  v=np.maximum(0.,-g.v);u=np.maximum(0.,-h.v)
  rho=np.minimum(.2,1.e-5+du*.55)
  merit_old=old+v@rho;merit_new=new+u@rho
  predicted=old-np.linalg.norm(r.v+j@d)**2/8+(v-np.maximum(0.,-g.v-a@d))@rho
  gain=merit_old-merit_new
  accept=gain>0. or (u.max()<2.e-7 and new<old)
  if accept:
   x,r,g,M=test,q,h,T
   if u.max()<=2.e-7 and (new<best or not feasible):best=new;xx=x.copy();feasible=True
   lm*=.4 if gain>.6*predicted else (1. if gain>.12*predicted else 2.)
   old=new
  else:lm*=4.
  lm=min(max(lm,2.e-12),1.e-1)
  if verbose and (l<4 or l%10==0):print('iter',l,round(old,10),round(g.v.min(),8),round(sz,6),round(lm,11),accept)
  if sz<8.e-7 and g.v.min()>-2.e-7:break
 if feasible and best<old+1.e-11:x=xx
 r,g,M=evaluate(x)
 print('end',n,m,l,round(time.monotonic()-t0,1),round(loss(r),12),round(g.v.min(),8),np.round(x[-2:],7),np.round(M.v.T,6))
 if g.v.min()<-1.e-6 and feasible:return xx
 return x
def tune(src,dst,gap=.005,margin=.002,fast=False):
 task,x=prepare(src,gap,margin)
 phases=[(4,5,75),(6,7,65),(8,9,45)] if not fast else [(4,4,52),(5,6,36)]
 for n,m,steps in phases:
  x=run(task,x,n,m,steps,float(os.getenv("WIDE_EMIN",23.521)),float(os.getenv("WIDE_FMIN",3.8005)))
  r,g,M=task.evaluate(x,n,m)
  save(dst,x[:33],task.I,task.slot,x[33],x[34],predicted=loss(r),margin=float(g.v.min()),gap=gap)
 d=report(dst,256)
 from precheck import precheck
 print({k:float(v)for k,v in precheck(get(dst,False)).items()})
if __name__=='__main__':tune(sys.argv[1],sys.argv[2],*map(float,sys.argv[3:]))
