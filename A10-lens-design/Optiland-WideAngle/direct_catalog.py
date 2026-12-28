"""Propose discrete glass substitutions from the exact overlap-integral derivatives."""
from profile_catalog import *
import profile_catalog as pc

def local(src):
 p=np.load('models/'+src+'_jac.npz');judge=p['x']
 def tangent(z,i,lam,mu,slack,reg,k=3):
  # Arrange optical loss in the same order of magnitude as the geometric fit.
  r=p['r']*.01611;J=p['rj']*.01611
  g=p['g'];K=p['gj'];scale=np.r_[np.full(30,.05),np.ones(32),.05,.05,np.ones(len(g)-64)]
  mask=g*scale<slack*.05
  vals=np.r_[r,g[mask]*mu*scale[mask]]
  jac=np.vstack([J,K[mask]*mu*scale[mask,None]])
  A=jac[:,:33];D=np.column_stack([jac[:,35:],vals])
  W=np.diag([1.]*16+[.24]*16+[1.])*lam
  T=-np.linalg.solve(A.T@A+W@W,A.T@D)
  Q=np.linalg.qr(np.vstack([A@T+D,W@T,np.diag([reg]*24+[0.])]),mode='r')
  return Q,T,judge
 return tangent
if __name__=='__main__':
 pc.tangent=local(sys.argv[1])
 batch(sys.argv[1],sys.argv[2],*map(int,sys.argv[3:]))
