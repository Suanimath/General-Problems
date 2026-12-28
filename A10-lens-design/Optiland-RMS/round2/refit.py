from solve import *
def refine(z,I,k=13,n=130):
 g=G[I]
 def fun(x):return ev(x,g,k)[0]
 def jac(x):return ev(x,g,k,True)
 return least_squares(fun,z,jac=jac,method='lm',max_nfev=n,x_scale=np.r_[[1.]*12,[3.]*12,1.],ftol=1e-12).x
if __name__=='__main__':
 best=1e4
 for label in sys.argv[2:]:
  z,I=load(label)
  for n in range(2):
   v=loss(z,G[I],14)
   print(label,n,v)
   if v<best:
    best=v;save(sys.argv[1],z,I,14)
   if n==0:z=refine(z,I)
