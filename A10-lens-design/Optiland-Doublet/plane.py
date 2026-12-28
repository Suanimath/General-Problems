"""Move the aperture from a spherical face to its front tangent plane.
The stop has a finite positive axial separation from the glass at the 6.25 mm rim."""
from finish import *
def plane(src,tag,eps=1.e-6):
 z,i,s=load(src);assert s==0;s=10
 print('start',measure(z,i,s,5,eps)[0])
 for k in [3,4,5]:
  z=refine(z,i,s,k,eps,nit=42,verbose=True)
  v,c,a=measure(z,i,s,k,eps);print('track',v,c,(v/20.)**2,a)
 assert a[0]>0
 save(tag,z,i,s,k=5,eps=eps)
if __name__=='__main__':plane(sys.argv[1],sys.argv[2],float(sys.argv[3]))
