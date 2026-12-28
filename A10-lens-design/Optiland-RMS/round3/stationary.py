"""Local stationarity and finite-difference curvature of the constrained fixed-glass design.
All derivatives refer to the scaled geometric coordinates of fine.py, not mechanical tolerances.
"""
from reserves import *
from scipy.linalg import null_space
def compute(key,k=14,check_hessian=True):
 cfg=json.load(open("models/"+key+".json"))
 z,ids=load("models/"+key)
 g=G[ids]
 ref=np.r_[z,cfg['efl'],cfg['fno']]
 omit=[0,23]+([8,19]if cfg['cement'] else [])
 idx=np.delete(np.arange(27),omit)
 sc=np.r_[[1.]*12,[2.5]*11,1.,.5,.6,.12][idx]
 zero=np.zeros(len(idx));eye=np.eye(len(idx))
 def fun(u):
  x=ref.copy();x[idx]+=sc*u
  y,_=trace(x[:26],g,k,dict(cfg,fno=x[26]))
  return np.r_[y[:-41]@y[:-41]*1.e6,y[-41:-1],x[25]-(49.5+cfg['reserve']),cfg['fno']-x[26]]
 labels=[s for j in range(12)for s in (f'center[{j}]',f'edge[{j}]',f'cap[{j}]')]
 labels+=['stop_left','stop_right','track','stop_fraction','efl','f_number']
 val=fun(zero);active=np.r_[0,np.flatnonzero(val[1:]<2.e-7)+1]
 def jac(h):
  return np.stack([(fun(d)[active]-fun(-d)[active])/(2*h)for d in eye*h],axis=1)
 d0=jac(1.e-6);d1=jac(5.e-7);g1=(4*d1-d0)/3.
 # L = squared RMS (um^2) - lambda^T slack, with slack >= 0.
 lam,res,rank,sing=np.linalg.lstsq(g1[1:].T,g1[0],rcond=1.e-12)
 a=np.r_[1.,-lam]
 projected_norm=float(np.linalg.norm(a@g1))
 rows=dict(zip([labels[l-1]for l in active[1:]],map(float,lam)))
 print(key,'RMS um',np.sqrt(val[0]),'dimension',len(idx),'active rank',rank,'grad norm',np.linalg.norm(g1[0]),'normal residual',projected_norm)
 print('multipliers',rows)
 out=dict(dataset=key,grid=k,active_rank=int(rank),n_free=int(len(idx)),rms_um=float(np.sqrt(val[0])),squared_rms_um2=float(val[0]),gradient_norm=float(np.linalg.norm(g1[0])),stationarity_residual=projected_norm,lambda_slack=rows)
 if check_hessian:
  U=null_space(g1[1:]);n=U.shape[1]
  def lag(t):return float(a@(fun(t)[active]-val[active]))
  def curvature(h):
   H=np.zeros((n,n))
   vec=h*U.T
   diag=np.array([lag(s)+lag(-s)for s in vec])
   for j,v in enumerate(vec):
    H[j,j]=diag[j]
    for m in range(j):
     t=vec[m]
     H[j,m]=H[m,j]=(lag(v+t)+lag(-v-t)-lag(v-t)-lag(-v+t))/4.
   return H/h**2
  p=curvature(.000035);q=curvature(.0000175)
  eig=np.linalg.eigvalsh((4*q-p)/3.)
  print('reduced Hessian eigenvalues',eig,'step difference',np.linalg.norm(p-q,ord=2))
  out.update(reduced_hessian_eigenvalues=eig.tolist(),hessian_step_difference=float(np.linalg.norm(p-q,ord=2)))
 json.dump(out,open('runs/local_'+key+'.json','w'),indent=2)
if __name__=='__main__':compute(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 14)

