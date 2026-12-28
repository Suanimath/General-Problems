"""Check reduced joint curvature on a retracted dispersion and shape path."""
from branch_refine import *
def check(key,tags):
 a=np.load('models/'+key+'_local.npz')
 x=a['x'];I=a['I'];ids=a['active'];slot=int(a['slot'])
 job=Task(I,slot,gap=.05,margin=.003);job.stop_clearance=.02;job.full_stop=False;job.dlimit=.019935
 job.extras=tuple(sorted(set(np.arange(.125,30.01,.125))-set(job.fields)))
 r,g,_=job.evaluate(x,8,9);base=polish.loss(r)
 cols=np.delete(np.arange(33),[np.argmax(abs(x[:16]))]+([31] if slot>=8 else []))
 result=[]
 def path(t,v):
  y=x+t*v
  for l in range(4):
   rp,gp,_=job.evaluate(y,8,9)
   b=g.v[ids]-gp.v[ids]
   if np.max(abs(b))<1.e-11:break
   y[cols]+=np.linalg.lstsq(gp.j[ids][:,cols],b,rcond=None)[0]
  return polish.loss(rp),float(np.max(abs(b))),float(gp.v.min())
 for dst in tags:
  _,J=load(dst)
  delta=(coords[J]-coords[I]).ravel();v=np.r_[a['step']@delta,0.,0.,delta]
  first=a['slope']@delta;second=delta@a['mat']@delta
  GN=delta@a['mat_GN']@delta
  tests=[]
  for eps in [.008,.004]:
   p,pe,pmin=path(eps,v);n,ne,nmin=path(-eps,v)
   grad=(p-n)/(2.*eps);H=(p+n-2.*base)/(eps*eps)
   tests.append(dict(step=eps,first=grad,second=H,contact_drift=max(pe,ne),slack=min(pmin,nmin)))
  print(dst,'pred',first,second,'GN',GN,'actual',tests[-1],flush=True)
  result.append(dict(glass=dst,first=first,second=second,gn=GN,tests=tests))
 Path('runs/'+key+'_mixed_check.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':check(sys.argv[1],sys.argv[2:])
