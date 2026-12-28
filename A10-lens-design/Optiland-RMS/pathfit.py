from relax import *
def path(z,I,flex=True,steps=95):
 x=np.r_[z,allh[I].ravel()] if flex else z
 g0=G[I]
 for k,mu,alpha in ([(0,.002,0),(1,.006,0),(1,.02,0),(1,.04,.0002),(1,.1,.0007),(1,.2,.005)] if flex else [])+[(1,.03,-1),(1,.2,-1),(1,1,-1)]:
  if alpha<0 and len(x)>25:
   I=ok[tree.query(x[25:].reshape(6,3))[1]]
   x=x[:25];g0=G[I]
  def fun(x):
   if alpha>=0:
    a=x[25:].reshape(6,3)
    cost=np.maximum(0,a@eq[:,:3].T+eq[:,3])
    y=ev(x[:25],a@V.T,k)[0]
    y=np.r_[y[:-41],mu*y[-41:],.001*cost.ravel(),alpha*(a-h[tree.query(a)[1]]).ravel()]
   else:
    y=ev(x,g0,k)[0];y[-41:]*=mu
   return y
  def jac(x):
   z=x[:25]
   if alpha<0:
    J=ev(z,g0,k,True);J[-41:]*=mu;return J
   a=x[25:].reshape(6,3);g=a@V.T
   y=ev(z,g,k)[0];m=len(y)
   J=np.zeros((m+6*len(eq)+18,43));J[:m,:25]=ev(z,g,k,True)
   v=a@eq[:,:3].T+eq[:,3]
   for i in range(6):
    J[m+i*len(eq):m+(i+1)*len(eq),25+i*3:28+i*3]=.001*(v[i]>0)[:,None]*eq[:,:3]
    for l in range(3):
     gg=g.copy();gg[i]+=1.e-6*V.T[l]
     J[:m,25+i*3+l]=(ev(z,gg,k)[0]-y)*1.e6
   J[m-41:m]*=mu
   J[-18:,25:]=alpha*np.eye(18)
   return J
  scale=np.r_[[1.]*12,[3.]*12,1.,[.8]*(len(x)-25)]
  x=least_squares(fun,x,jac=jac,method='lm',max_nfev=steps,x_scale=scale,ftol=1e-9).x
  print(round(1000*np.linalg.norm(fun(x)),3),end=' ',flush=True)
 return x,I
if __name__=='__main__':
 import glob
 j=int(sys.argv[1])
 files=sorted((glob.glob('seed*.json') or glob.glob('starts/seed*.json')),key=lambda p:json.load(open(p))['proxy_um'])
 for i in range(j,32,4):
  src=files[i][:-5]
  if i==0:src='ex60'
  z,I=load(src)
  z,I=path(z,I)
  print(src,i,loss(z,G[I],2),flush=True);save('p%02d'%i,z,I)
