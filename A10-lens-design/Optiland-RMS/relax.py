from solve import *
from scipy.spatial import ConvexHull,cKDTree
# n_d, F-C dispersion, partial dispersion anomaly
U=np.array([[0,12,0],[80,0,-80],[900,-3000,2100]],float)
V=np.linalg.inv(U)
allh=G@U.T
ok=np.flatnonzero([not n.startswith('MISC:') for n in names])
h=allh[ok];tree=cKDTree(h)
eq=ConvexHull(h).equations
def relax(z,I):
 x=np.r_[z,allh[I].ravel()]
 k=1
 for alpha,steps in [(0,180),(.0001,95),(.0006,70),(.004,40)]:
  def fun(x):
   a=x[25:].reshape(6,3)
   cost=np.maximum(0,(a@eq[:,:3].T+eq[:,3]).max(axis=1))
   return np.r_[ev(x[:25],a@V.T,k)[0],.004*cost,alpha*(a-h[tree.query(a)[1]]).ravel()]
  def jac(x):
   a=x[25:].reshape(6,3);g=a@V.T;z=x[:25]
   y=ev(z,g,k)[0]
   J=np.zeros((len(y)+24,43));J[:len(y),:25]=ev(z,g,k,True)
   v=a@eq[:,:3].T+eq[:,3]
   for i in range(6):
    j=v[i].argmax()
    if v[i,j]>0:J[len(y)+i,25+3*i:28+3*i]=.004*eq[j,:3]
    for l in range(3):
     gg=g.copy();gg[i]+=1e-6*V.T[l]
     J[:len(y),25+i*3+l]=(ev(z,gg,k)[0]-y)*1.e6
   J[-18:,25:]=alpha*np.eye(18)
   return J
  x=least_squares(fun,x,jac=jac,method='lm',max_nfev=steps,x_scale='jac').x
  I=ok[tree.query(x[25:].reshape(6,3))[1]]
  print(round(1000*np.linalg.norm(fun(x)),4),end=' ',flush=True)
 return x[:25],I
if __name__=='__main__':
 import glob
 start=int(sys.argv[1])
 files=sorted((glob.glob('seed*.json') or glob.glob('starts/seed*.json')),key=lambda p:json.load(open(p))['proxy_um'])
 for i in range(start,min(36,len(files)),4):
  label='r%02d'%i
  z,I=load(files[i][:-5])
  z,I=relax(z,I)
  z=fit(z,G[I],1,145)
  print(label,loss(z,G[I],2),flush=True)
  save(label,z,I)
