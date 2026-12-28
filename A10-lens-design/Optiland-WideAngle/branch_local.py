"""True mixed material and geometry curvature in a fixed active set.

Calculate the local reduced Hessian in feasible joint coordinates
before eliminating shape.  Ordinary catalog recovery includes a
separate finite-step trust charge for geometry, not a gain estimate.
"""
from branch_refine import *
from scipy.linalg import null_space
from scipy.optimize import nnls
import resource

def profile(key,n=8,m=9):
 assert key.startswith('branch_')
 z,I=load(key);cfg=json.loads(Path('models/'+key+'.json').read_text())
 slot=cfg['slot'];x=np.r_[transfer(z,G[I],np.full((8,3),1.65)),cfg['efl'],cfg['fno'],coords[I].ravel()]
 job=Task(I,slot,gap=.05,margin=.003);job.stop_clearance=.02;job.full_stop=False;job.dlimit=.019935
 job.extras=tuple(sorted(set(np.arange(.125,30.01,.125))-set(job.fields)))
 r,g,M=job.evaluate(x,n,m)
 assert g.v.min()>-5.e-7
 fixed=[np.argmax(abs(x[:16]))]+([31] if slot>=8 else [])
 scale=np.r_[[1.]*16,[3.]*15,1.,.4];S=np.delete(np.diag(scale),fixed,axis=1)
 G0=r.v@r.j/4.
 contacts=np.flatnonzero(g.v<5.e-7)
 A=g.j[contacts,:33]@S;b=g.j[contacts,35:]
 norms=np.linalg.norm(A,axis=1)
 lam,err=nnls((A/norms[:,None]).T,G0[:33]@S);lam/=norms
 keep=lam>1.e-11;A=A[keep];b=b[keep];idx=contacts[keep];L=lam[keep]
 Q=null_space(A);T=-np.linalg.lstsq(A,b,rcond=None)[0]
 assert np.max(abs(A@T+b))<1.e-8
 C=np.zeros((len(x),Q.shape[1]+24));C[:33]=S@np.column_stack([Q,T]);C[35:,-24:]=np.eye(24)
 gradient=(G0-L@g.j[idx])@C
 J=r.j@C;GN=J.T@J/4.
 def grad(y):
  u,v,_=job.evaluate(y,n,m)
  return (u.v@u.j/4.-L@v.j[idx])@C
 H=[]
 for j,a in enumerate(C.T):
  eps=1.0e-5/max(1.,np.linalg.norm(a)/4.)
  H.append((grad(x+eps*a)-grad(x-eps*a))/(2.*eps))
 H=np.stack(H);skew=np.linalg.norm(H-H.T)/np.linalg.norm(H);H=.5*(H+H.T)
 nfree=len(H)-24
 eig=np.linalg.eigvalsh(H[:nfree,:nfree]);assert eig.min()>0.
 def reduce(H):
  Z=np.vstack([-np.linalg.solve(H[:nfree,:nfree],H[:nfree,nfree:]),np.eye(24)])
  return Z.T@H@Z,C@Z,Z.T@gradient
 A0,T0,g0=reduce(H);A1,T1,g1=reduce(GN)
 info=dict(key=key,score=polish.loss(r),stationarity_norm=err,max_skew=skew,active=idx.tolist(),dim=nfree,
      min_eig_shape=eig.min(),material_eig=np.linalg.eigvalsh(A0).tolist(),gn_eig=np.linalg.eigvalsh(A1).tolist(),
      peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.)
 print(key,'score',info['score'],'shape modes',nfree,'skew',skew,'worst material',info['material_eig'][:4],'RSS',info['peak_rss_MiB'],flush=True)
 np.savez('models/'+key+'_local.npz',x=x,I=I,H=H,GN=GN,C=C,gradient=gradient,mat=A0,step=T0[:33],slope=g0,
          mat_GN=A1,step_GN=T1[:33],slope_GN=g1,margin=g.v,margin_grad=g.j@T0,slot=slot,active=idx)
 Path('runs/'+key+'_local.json').write_text(json.dumps(info,indent=2)+'\n')
if __name__=='__main__':
 for key in sys.argv[1:]:profile(key)
