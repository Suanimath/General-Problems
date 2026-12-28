from adj import *
from physical import unpack,transport,coords
def check(label,mixed,violated):
 z,i=load(label);g=G[i];q=cp.asarray(g[None].copy())
 if violated:
  z[12]*=.8;z[22]*=.8;z[19]=-.4;z[17]=-.45;z[24]-=2.
 if mixed:z=np.r_[transport(z,g,np.full_like(g,1.65)),coords(g).ravel()]
 p=cp.asarray(z[None].copy());D=len(z)
 J=optical(p,q,13,True,it=4)[0].get()
 def val(x):
  if mixed:
   zz,gg=unpack(x[None,:])
   return ev(zz[0],gg[0],13)[0]
  return ev(x,g,13)[0]
 eps=2.e-7;h=eps*np.eye(D)
 a=np.stack([val(z+t)for t in h]);b=np.stack([val(z-t)for t in h])
 f=val(z)
 num=(a-b)/(2*eps);oneside=(a-f)/eps
 # a hinge is nonsmooth when the perturbation crosses a physical bound
 print(label,mixed,violated,'abs',abs(f-J[0]).max())
 for sel in [slice(None,-41),slice(-41,None)]:
  A=J[1:,sel];B=num[:,sel];C=oneside[:,sel]
  print('dJ central,1s',np.linalg.norm(A-B)/max(1e-7,np.linalg.norm(B)),np.linalg.norm(A-C)/max(1e-7,np.linalg.norm(C)),np.max(abs(A-C)))
  if sel.stop is not None:assert np.linalg.norm(A-B)<3.e-5*np.linalg.norm(B)
  elif violated:assert np.max(abs(A-C))<1e-4
if __name__=='__main__':
 for mid in [False,True]:
  for violation in [False,True]:
   check(sys.argv[1],mid,violation)
