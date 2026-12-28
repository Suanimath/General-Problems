from solve import *
for label in sys.argv[1:]:
 z,I=load(label)
 g=G[I]
 for k,mu,n in [(4,.025,160),(4,.15,120),(2,1,120),(3,1,50)]:
  def fun(z):
   f=ev(z,g,k)[0];f[-41:]*=mu;return f
  def jac(z):
   v=ev(z,g,k,True);v[-41:]*=mu;return v
  t=least_squares(fun,z,jac=jac,method='lm',max_nfev=n,x_scale=np.r_[[1.]*12,[3.]*12,1.]).x
  if loss(t,g,3)<20:z=t
  print(label,k,loss(z,g,3),flush=True)
 save('end'+label,z,I,3)
