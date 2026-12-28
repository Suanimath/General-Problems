"""Profile all geometry out of the continuous complex OTF Jacobian.

The three coordinates of each catalog spectrum enter analytically via real
refractive-index variations of Snell refraction and Fermat's eikonal. The
discrete substitution proposals fix catalog absorption at the parent value.
"""
from optimize import *
def pack(label):
 task,x=prepare(label)
 z=transfer(x[:33],G[task.I],np.full((8,3),1.65))
 u=np.r_[z,x[33:],coords[task.I].ravel()]
 return task,x,u
def check(label):
 task,x,u=pack(label)
 base=task.evaluate(x,4,5);y=task.evaluate(u,4,5)
 for a,b in zip(base,y):
  err=np.max(abs(a.v-b.v));print('identity',err);assert err<1.e-7
 for v in np.random.default_rng(128).normal(size=(5,24)):
  dx=np.r_[np.zeros(35),v]
  eps=3.e-6
  plus=task.evaluate(u+dx*eps,4,5);minus=task.evaluate(u-dx*eps,4,5)
  for a,b,c in zip(y,plus,minus):
   num=(b.v-c.v)/(2.*eps);pred=a.j@dx
   rel=np.linalg.norm(num-pred)/np.linalg.norm(num)
   print('change',rel,np.max(abs(num-pred)))
   assert rel<6.e-4
def export(src):
 task,x,u=pack(src)
 r,g,M=task.evaluate(u,6,7)
 print('score',np.mean((1-M.v)**2),'slack',g.v.min())
 np.savez('models/'+src+'_jac.npz',r=r.v,rj=r.j,g=g.v,gj=g.j,x=u,I=task.I)
if __name__=='__main__':
 check(sys.argv[1])
 for name in sys.argv[1:]:export(name)
