"""Reduced curvature on the active optical and mechanical manifold.

The fixed focal length and F-number, scale gauge and unused stop
fraction are removed first.  Positive multiplier contacts identify
the equalities used in the second variation.
"""
from branch_refine import *
from scipy.linalg import null_space
from scipy.optimize import nnls
from shadow import labels
import resource

def measure(key,n=6,m=7):
 data=json.loads(Path('models/'+key+'.json').read_text())
 z,i=load(key);slot=data['slot'];x=np.r_[z,data['efl'],data['fno']]
 job=Task(i,slot,gap=.05,margin=.003)
 job.full_stop=False;job.hold_nominal=True;job.stop_clearance=.02;job.dlimit=.019935
 job.extras=tuple(sorted(set(np.arange(.125,30.01,.125))-set(job.fields)))
 fixed=[np.argmax(abs(x[:16])),33,34]+([31] if slot>=8 else [])
 scale=np.r_[[1.]*16,[3.]*15,1.,.4,.5,.04]
 S=np.delete(np.diag(scale),fixed,axis=1)
 r,g,M=job.evaluate(x,n,m)
 h=(r.v@r.j@S)/4.;A=g.j@S
 ids=np.flatnonzero(g.v<5.e-7);active=A[ids];w=np.linalg.norm(active,axis=1)
 if np.min(w)<1.e-15:raise ValueError('singular')
 lam,err=nnls((active/w[:,None]).T,h);lam/=w
 keep=lam>1.e-12;B=active[keep]
 N=null_space(B);Q=S@N;L=lam[keep];idx=ids[keep]
 # The Gauss-Newton approximation omits OPD and constraint curvature.
 J=r.j@Q;GN=J.T@J/4.
 def value(y):
  p,c,_=job.evaluate(y,n,m)
  f=p.v@p.v/8.-L@c.v[idx]
  grad=(p.v@p.j/4.-L@c.j[idx])@Q
  return f,grad
 p0=polish.loss(r)-L@g.v[idx]
 hess=[];diag=[];eps=.00004
 for v in Q.T:
  a,d=value(x+eps*v);b,e=value(x-eps*v)
  hess.append((d-e)/(2.*eps));diag.append((a+b-2.*p0)/(eps**2))
 H=np.stack(hess);sym=np.linalg.norm(H-H.T)/np.linalg.norm(H)
 H=.5*(H+H.T);eig,U=np.linalg.eigh(H)
 key_out=(key if key.startswith('branch_') else 'branch_'+key)+('_'+str(n)+'x'+str(m) if (n,m)!=(6,7) else '')
 info=dict(key=key,quadrature=[n,m],score=polish.loss(r),slack=float(g.v.min()),
      free=len(h),gradient_norm=float(np.linalg.norm(h)),projected_gradient_norm=float(np.linalg.norm(h@N)),
      contacts={labels(job)[k]:float(v)for k,v in zip(idx,L)},active_rank=int(np.linalg.matrix_rank(B)),
      active_candidates=[labels(job)[j]for j in ids],eigenvalues=eig.tolist(),gauss_newton=np.linalg.eigvalsh(GN).tolist(),
      hessian_skew=sym,diagonal_relative_error=np.linalg.norm(np.array(diag)-H.diagonal())/np.linalg.norm(H.diagonal()),
      peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.)
 Path('runs/'+key_out+'_hessian.json').write_text(json.dumps(info,indent=2)+'\n')
 np.savez('models/'+key_out+'_hessian.npz',x=x,I=i,eigenvalues=eig,directions=Q@U,grad=(h@N)@U,active=idx,lagrange=L,
          jacobian=g.j[ids],slack=g.v[ids],gauss_newton=GN,hessian=H,slot=slot,efl=x[-2],fno=x[-1])
 print(key,info['score'],'contacts',len(idx),'of',len(ids),'proj',info['projected_gradient_norm'],'hessian',eig[:5],
       'GN',info['gauss_newton'][:4],'sym',sym,'err diag',info['diagonal_relative_error'],flush=True)
if __name__=='__main__':
 for key in sys.argv[1:]:measure(key,int(os.getenv('BRANCH_N',6)),int(os.getenv('BRANCH_M',7)))
